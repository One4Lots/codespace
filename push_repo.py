#!/usr/bin/env python3
"""Production-grade, resumable whole-repository pushes to GitHub over SSH.

The default planner makes one pass over the Git object graph and measures the
new uncompressed objects introduced by each first-parent commit. This avoids
the repeated full-history scans used by older planners.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shlex
import signal
import subprocess
import sys
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional


MIB = 1024 * 1024
OBJECT_BATCH_SIZE = 128
PROGRESS_OBJECTS = 10_000
PROGRESS_COMMITS = 1_000
INFO_CACHE_LIMIT = 100_000


class GitError(Exception):
    """A Git command or object-database operation failed."""


class PushFailed(Exception):
    """A push failed; the remote can be inspected and the command rerun."""


@dataclass(frozen=True)
class Entry:
    source: str
    result_sha: str
    label: str


@dataclass(frozen=True)
class PushTuning:
    pack_threads: Optional[int] = None
    compression_level: Optional[int] = None


@dataclass(frozen=True)
class Plan:
    ref: str
    entries: list[Entry]
    description: str
    history_tip: Optional[str] = None


@dataclass(frozen=True)
class CommitInfo:
    tree: str
    parents: tuple[str, ...]


class GitRepo:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        probe = self.git(["rev-parse", "--is-inside-work-tree"], check=False)
        if probe.returncode != 0 or probe.stdout.strip() != "true":
            raise GitError(f"Not a Git working tree: {self.path}")
        fmt = self.git(["rev-parse", "--show-object-format"], check=False)
        self.hash_length = 32 if fmt.returncode == 0 and fmt.stdout.strip() == "sha256" else 20

    def git(self, args: list[str], input_text: Optional[str] = None, check: bool = True):
        proc = subprocess.run(
            ["git", "-C", self.path, *args],
            input=input_text,
            text=True,
            capture_output=True,
        )
        if check and proc.returncode != 0:
            message = proc.stderr.strip() or proc.stdout.strip() or "git command failed"
            raise GitError(message)
        return proc

    def out(self, args: list[str]) -> str:
        return self.git(args).stdout.strip()

    def refs(self, namespace: str) -> list[str]:
        output = self.out(["for-each-ref", "--format=%(refname)", namespace])
        return [line for line in output.splitlines() if line]

    def rev_parse(self, ref: str, commit: bool = False) -> str:
        return self.out(["rev-parse", "--verify", ref + ("^{commit}" if commit else "")])

    def first_parent_chain(self, tip: str) -> list[str]:
        output = self.out(["rev-list", "--first-parent", "--reverse", tip])
        chain = [line for line in output.splitlines() if line]
        if not chain or chain[-1] != tip:
            raise GitError(f"Could not build a first-parent chain for {tip}")
        return chain

    def is_ancestor(self, old: str, new: str) -> bool:
        return self.git(["merge-base", "--is-ancestor", old, new], check=False).returncode == 0

    def remote_sha(self, remote: str, ref: str) -> str:
        proc = self.git(["ls-remote", remote, ref], check=False)
        if proc.returncode != 0:
            message = proc.stderr.strip() or proc.stdout.strip() or "ls-remote failed"
            raise GitError(f"Could not read {ref} from {remote}: {message}")
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1] == ref:
                return parts[0]
        return ""


def scan_large_blobs(repo: GitRepo, limit_bytes: int) -> list[tuple[str, int]]:
    """Stream all pushed blobs through Git without loading the object list in RAM."""
    if not repo.refs("refs/heads") and not repo.refs("refs/tags"):
        return []

    rev_list: Optional[subprocess.Popen] = None
    names: Optional[subprocess.Popen] = None
    cat_file: Optional[subprocess.Popen] = None
    try:
        # awk removes optional path names while preserving a streaming pipeline.
        # This works with older Git versions that lack rev-list --no-object-names.
        rev_list = subprocess.Popen(
            ["git", "-C", repo.path, "rev-list", "--objects", "--branches", "--tags"],
            stdout=subprocess.PIPE,
        )
        names = subprocess.Popen(["awk", "{print $1}"], stdin=rev_list.stdout, stdout=subprocess.PIPE)
        rev_list.stdout.close()
        cat_file = subprocess.Popen(
            ["git", "-C", repo.path, "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
            stdin=names.stdout,
            stdout=subprocess.PIPE,
        )
        names.stdout.close()

        large: dict[str, int] = {}
        scanned = 0
        assert cat_file.stdout is not None
        for raw_line in cat_file.stdout:
            scanned += 1
            if scanned % 100_000 == 0:
                print(f"  large-file scan: {scanned:,} objects...", file=sys.stderr, flush=True)
            parts = raw_line.decode().split()
            if len(parts) >= 3 and parts[1] == "blob":
                try:
                    size = int(parts[2])
                except ValueError:
                    continue
                if size > limit_bytes:
                    large[parts[0]] = size
        cat_file.stdout.close()
        rev_status = rev_list.wait()
        names_status = names.wait()
        cat_status = cat_file.wait()
        if rev_status != 0 or names_status != 0 or cat_status != 0:
            raise GitError(
                f"Large-file scan failed (rev-list={rev_status}, awk={names_status}, cat-file={cat_status})"
            )
        return sorted(large.items(), key=lambda item: item[1], reverse=True)
    except BaseException as exc:
        # Do not leave a producer blocked if startup, parsing, or wait fails.
        for proc in (cat_file, names, rev_list):
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
        for proc in (cat_file, names, rev_list):
            if proc is not None:
                try:
                    proc.wait()
                except (OSError, subprocess.SubprocessError):
                    pass
        if isinstance(exc, (GitError, KeyboardInterrupt)):
            raise
        raise GitError(f"Large-file scan failed: {exc}") from exc


def check_large_files(repo: GitRepo, limit_mb: int, action: str) -> None:
    limit_bytes = limit_mb * MIB
    print("Scanning pushed history for large blobs...", file=sys.stderr, flush=True)
    large = scan_large_blobs(repo, limit_bytes)
    if not large:
        print(f"Large-file scan passed: no blob exceeds {limit_mb} MiB.", file=sys.stderr, flush=True)
        return
    print(f"Found {len(large)} blob(s) larger than {limit_mb} MiB:", file=sys.stderr)
    for oid, size in large:
        print(f"  {oid}  {size / MIB:.1f} MiB", file=sys.stderr)
    message = (
        "GitHub rejects blobs larger than its large-file limit. Use Git LFS or GitHub releases "
        "for those files; this script does not rewrite repository history. "
        "To locate a blob path, run: git rev-list --objects --all | grep <blob-id>"
    )
    if action == "error":
        raise GitError(message)
    print(f"WARNING: continuing despite large blobs (--large-file-action warn). {message}", file=sys.stderr)


class SSHAgentManager:
    """Maintain a usable GitHub identity in ssh-agent for every push."""

    def __init__(self, key_path: Optional[str] = None):
        self.key_path = key_path
        self.started_pid: Optional[int] = None
        self.ready = False
        self._key: Optional[str] = None
        self._fingerprint: Optional[str] = None
        self._confirmed = False
        self._announced = False
        self._recovery_attempted = False

    def _agent_listing(self) -> Optional[str]:
        if not os.environ.get("SSH_AUTH_SOCK"):
            return None
        try:
            proc = subprocess.run(["ssh-add", "-l"], text=True, capture_output=True)
        except OSError as exc:
            raise GitError(f"ssh-add is unavailable: {exc}") from exc
        return proc.stdout if proc.returncode == 0 else None

    def _start_agent(self) -> None:
        if self.started_pid is not None:
            self.close()
        try:
            proc = subprocess.run(["ssh-agent", "-s"], text=True, capture_output=True)
        except OSError as exc:
            raise GitError(f"ssh-agent is unavailable: {exc}") from exc
        if proc.returncode != 0:
            raise GitError(proc.stderr.strip() or "Could not start ssh-agent")
        socket_match = re.search(r"SSH_AUTH_SOCK=([^;]+)", proc.stdout)
        pid_match = re.search(r"SSH_AGENT_PID=(\d+)", proc.stdout)
        if not socket_match or not pid_match:
            raise GitError("Could not parse ssh-agent environment output")
        os.environ["SSH_AUTH_SOCK"] = socket_match.group(1)
        os.environ["SSH_AGENT_PID"] = pid_match.group(1)
        self.started_pid = int(pid_match.group(1))
        self.ready = False
        self._confirmed = False

    def _read_fingerprint(self, key: str) -> Optional[str]:
        public_key = key + ".pub"
        if not os.path.isfile(public_key):
            return None
        try:
            proc = subprocess.run(["ssh-keygen", "-lf", public_key], text=True, capture_output=True)
        except OSError:
            return None
        if proc.returncode != 0:
            return None
        parts = proc.stdout.split()
        return parts[1] if len(parts) >= 2 else None

    def _default_key(self) -> str:
        if self._key is not None:
            return self._key
        if self.key_path:
            path = os.path.abspath(os.path.expanduser(self.key_path))
            if not os.path.isfile(path):
                raise GitError(f"SSH private key not found: {path}")
            self._key = path
            self._fingerprint = self._read_fingerprint(path)
            return path

        # Ask OpenSSH for the identity files configured for github.com. This
        # respects ~/.ssh/config and avoids adding the wrong default key.
        try:
            proc = subprocess.run(
                ["ssh", "-G", "github.com"], text=True, capture_output=True, timeout=10
            )
        except (OSError, subprocess.TimeoutExpired):
            proc = None
        if proc is not None and proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if not line.startswith("identityfile "):
                    continue
                try:
                    parts = shlex.split(line)
                except ValueError:
                    continue
                if len(parts) < 2:
                    continue
                path = os.path.abspath(os.path.expanduser(parts[1]))
                if os.path.isfile(path):
                    self._key = path
                    self._fingerprint = self._read_fingerprint(path)
                    return path

        for name in ("id_rsa", "id_ed25519", "id_ecdsa"):
            path = os.path.expanduser(f"~/.ssh/{name}")
            if os.path.isfile(path):
                self._key = path
                self._fingerprint = self._read_fingerprint(path)
                return path
        raise GitError(
            "No SSH private key found. Pass --ssh-key /path/to/key or add your "
            "GitHub key to an existing ssh-agent."
        )

    def ensure(self) -> None:
        key = self._default_key()
        listing = self._agent_listing()
        fingerprint = self._fingerprint

        # Revalidate on every push. A confirmed agent only needs a cheap
        # listing check; a missing listing means it may have died and must be
        # re-established rather than causing repeated SSH failures.
        if listing is not None and (self._confirmed or (fingerprint and fingerprint in listing)):
            if not self._announced:
                print("Using the SSH agent with the GitHub identity.", file=sys.stderr, flush=True)
                self._announced = True
            self.ready = True
            self._confirmed = True
            return

        socket = os.environ.get("SSH_AUTH_SOCK")
        was_confirmed = self._confirmed
        if listing is None and (not socket or not os.path.exists(socket)):
            if was_confirmed and self._recovery_attempted:
                raise GitError("SSH agent remained unavailable after recovery; rerun after restoring ssh-agent")
            self._start_agent()
            if was_confirmed:
                self._recovery_attempted = True
            print("Started ssh-agent.", file=sys.stderr, flush=True)
        elif listing is None and was_confirmed:
            # The previously confirmed agent is no longer responsive. Allow one
            # recovery attempt so a broken agent cannot cause a prompt loop.
            if self._recovery_attempted:
                raise GitError("SSH agent remained unavailable after recovery; rerun after restoring ssh-agent")
            self._start_agent()
            self._recovery_attempted = True
            print("SSH agent was unavailable; started a fresh agent.", file=sys.stderr, flush=True)

        print(f"Adding {key} to ssh-agent. Enter its passphrase once.", file=sys.stderr, flush=True)
        try:
            proc = subprocess.run(["ssh-add", key])
        except OSError as exc:
            raise GitError(f"Could not run ssh-add: {exc}") from exc
        if proc.returncode != 0:
            raise GitError("ssh-add failed; check the key passphrase and try again")
        self.ready = True
        self._confirmed = True
        self._announced = True

    def close(self) -> None:
        self.ready = False
        self._confirmed = False
        if self.started_pid is not None:
            try:
                os.kill(self.started_pid, signal.SIGTERM)
            except (ProcessLookupError, OSError):
                pass
            self.started_pid = None


class ObjectStore:
    """Batched cat-file access without reading blob contents."""

    def __init__(self, repo_path: str):
        self.info_proc = subprocess.Popen(
            [
                "git",
                "-C",
                repo_path,
                "cat-file",
                "--batch-check=%(objectname) %(objecttype) %(objectsize)",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.raw_proc = subprocess.Popen(
            ["git", "-C", repo_path, "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.info_cache: OrderedDict[str, tuple[str, int]] = OrderedDict()

    def close(self) -> None:
        for proc in (self.info_proc, self.raw_proc):
            if proc.stdin and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
        for proc in (self.info_proc, self.raw_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            except OSError:
                pass

    def info_many(self, oids: list[str]) -> dict[str, tuple[str, int]]:
        result: dict[str, tuple[str, int]] = {}
        missing: list[str] = []
        for oid in dict.fromkeys(oids):
            if oid in self.info_cache:
                result[oid] = self.info_cache[oid]
                self.info_cache.move_to_end(oid)
            else:
                missing.append(oid)

        for start in range(0, len(missing), OBJECT_BATCH_SIZE):
            batch = missing[start : start + OBJECT_BATCH_SIZE]
            payload = ("\n".join(batch) + "\n").encode()
            self.info_proc.stdin.write(payload)
            self.info_proc.stdin.flush()
            lines: list[str] = []
            for _ in batch:
                line = self.info_proc.stdout.readline()
                if not line:
                    raise GitError("git cat-file --batch-check stopped unexpectedly")
                lines.append(line.decode().strip())
            for oid, line in zip(batch, lines):
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        value = (parts[1], int(parts[2]))
                    except ValueError:
                        value = ("missing", 0)
                else:
                    value = ("missing", 0)
                result[oid] = value
                self.info_cache[oid] = value
                self.info_cache.move_to_end(oid)
                if len(self.info_cache) > INFO_CACHE_LIMIT:
                    self.info_cache.popitem(last=False)
        return {oid: result[oid] for oid in oids}

    def _read_exact(self, size: int) -> bytes:
        chunks: list[bytes] = []
        remaining = size
        while remaining:
            chunk = self.raw_proc.stdout.read(remaining)
            if not chunk:
                raise GitError("git cat-file --batch stopped unexpectedly")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def raw_object(self, oid: str) -> tuple[str, bytes, int]:
        self.raw_proc.stdin.write(oid.encode() + b"\n")
        self.raw_proc.stdin.flush()
        header = self.raw_proc.stdout.readline().decode().strip()
        parts = header.split()
        if len(parts) < 3:
            raise GitError(f"Object not found or invalid cat-file response: {oid}: {header}")
        try:
            size = int(parts[2])
        except ValueError as exc:
            raise GitError(f"Invalid cat-file header for {oid}: {header}") from exc
        data = self._read_exact(size)
        if self.raw_proc.stdout.read(1) != b"\n":
            raise GitError(f"Invalid cat-file payload terminator for {oid}")
        return parts[1], data, size


def parse_commit(data: bytes) -> CommitInfo:
    tree: Optional[str] = None
    parents: list[str] = []
    for line in data.split(b"\n"):
        if not line:
            break
        if line.startswith(b"tree "):
            tree = line[5:].decode()
        elif line.startswith(b"parent "):
            parents.append(line[7:].decode())
    if tree is None:
        raise GitError("Commit object has no tree")
    return CommitInfo(tree, tuple(parents))


def parse_tree(data: bytes, hash_length: int):
    pos = 0
    while pos < len(data):
        space = data.find(b" ", pos)
        if space < 0:
            raise GitError("Invalid tree entry mode")
        nul = data.find(b"\0", space + 1)
        if nul < 0:
            raise GitError("Invalid tree entry name")
        try:
            mode = int(data[pos:space], 8)
        except ValueError as exc:
            raise GitError("Invalid tree entry mode") from exc
        start = nul + 1
        end = start + hash_length
        if end > len(data):
            raise GitError("Truncated tree object ID")
        yield mode, data[start:end].hex()
        pos = end


class ObjectGraphPlanner:
    """Compute exact new-object sizes for each first-parent commit in one pass."""

    def __init__(self, repo: GitRepo):
        self.repo = repo
        self.store = ObjectStore(repo.path)
        self.reachable: set[str] = set()
        self.current_size = 0
        self.objects_seen = 0

    def close(self) -> None:
        self.store.close()

    def mark(self, oid: str, size: int) -> None:
        self.reachable.add(oid)
        self.current_size += size
        self.objects_seen += 1
        if self.objects_seen % PROGRESS_OBJECTS == 0:
            print(f"  scanned {self.objects_seen:,} objects...", file=sys.stderr, flush=True)

    def visit(self, start: str) -> None:
        # Explicit stacks avoid Python's recursion limit on long kernel histories.
        stack: list[tuple[str, str]] = [("commit", start)]
        while stack:
            kind, oid = stack.pop()
            if oid in self.reachable:
                continue
            if kind == "commit":
                typ, data, size = self.store.raw_object(oid)
                if typ != "commit":
                    raise GitError(f"Expected commit {oid}, got {typ}")
                self.mark(oid, size)
                info = parse_commit(data)
                stack.append(("tree", info.tree))
                stack.extend(("commit", parent) for parent in info.parents)
                continue

            typ, data, size = self.store.raw_object(oid)
            if typ != "tree":
                raise GitError(f"Expected tree {oid}, got {typ}")
            self.mark(oid, size)
            blobs: list[str] = []
            for mode, child in parse_tree(data, self.repo.hash_length):
                if child in self.reachable:
                    continue
                file_type = mode & 0o170000
                if file_type == 0o040000:
                    stack.append(("tree", child))
                elif file_type == 0o160000:
                    # A gitlink names a submodule commit, not an object in this repo.
                    continue
                else:
                    blobs.append(child)
            blobs = list(dict.fromkeys(blobs))
            if blobs:
                infos = self.store.info_many(blobs)
                for child in blobs:
                    if child in self.reachable:
                        continue
                    child_type, blob_size = infos[child]
                    if child_type == "commit":
                        continue
                    if child_type != "blob":
                        raise GitError(f"Expected blob {child}, got {child_type}")
                    self.mark(child, blob_size)

    def scan(self, chain: list[str]) -> list[int]:
        self.reachable = set()
        self.objects_seen = 0
        sizes: list[int] = []
        for index, commit in enumerate(chain, start=1):
            self.current_size = 0
            self.visit(commit)
            sizes.append(self.current_size)
            if index % PROGRESS_COMMITS == 0 and index < len(chain):
                print(f"  scanned {index:,}/{len(chain):,} commits...", file=sys.stderr, flush=True)
        return sizes


def choose_size_indices(step_sizes: list[int], target: int) -> list[int]:
    """Partition positive per-commit object sizes into target-sized chunks."""
    if not step_sizes:
        raise GitError("Cannot plan an empty commit chain")
    if len(step_sizes) == 1:
        return [0]
    indices: list[int] = []
    pending = step_sizes[0]
    for index in range(1, len(step_sizes)):
        if pending + step_sizes[index] > target:
            indices.append(index - 1)
            pending = step_sizes[index]
        else:
            pending += step_sizes[index]
    if not indices or indices[-1] != len(step_sizes) - 1:
        indices.append(len(step_sizes) - 1)
    return indices


def choose_count_indices(
    length: int,
    commits_per_chunk: Optional[int],
    target_chunks: Optional[int] = None,
) -> list[int]:
    if length <= 0:
        raise GitError("Cannot plan an empty commit chain")
    if commits_per_chunk is not None:
        step = commits_per_chunk
    else:
        chunks = target_chunks or 10
        if chunks <= 0:
            raise GitError("target-chunks must be positive")
        step = max(1, math.ceil(length / chunks))
    if step <= 0:
        raise GitError("commits-per-chunk must be positive")
    indices = list(range(step - 1, length, step))
    if not indices or indices[-1] != length - 1:
        indices.append(length - 1)
    return indices


class ChunkPlanner:
    def __init__(
        self,
        repo: GitRepo,
        mode: str,
        chunk_mb: int,
        commits_per_chunk: Optional[int],
        target_chunks: Optional[int] = None,
    ):
        self.repo = repo
        self.mode = mode
        self.target = chunk_mb * MIB
        self.commits_per_chunk = commits_per_chunk
        self.target_chunks = target_chunks
        self.graph = ObjectGraphPlanner(repo) if mode == "size" else None
        self.cache: dict[str, list[Entry]] = {}

    def close(self) -> None:
        if self.graph is not None:
            self.graph.close()

    def plan(self, tip: str) -> list[Entry]:
        if tip in self.cache:
            return self.cache[tip]
        chain = self.repo.first_parent_chain(tip)
        if self.mode == "size":
            assert self.graph is not None
            step_sizes = self.graph.scan(chain)
            indices = choose_size_indices(step_sizes, self.target)
            entries: list[Entry] = []
            previous = -1
            for number, index in enumerate(indices, start=1):
                size = sum(step_sizes[previous + 1 : index + 1])
                label = f"checkpoint {number}/{len(indices)} (~{size / MIB:.1f} MiB new objects)"
                if size > self.target:
                    label += " [indivisible commit exceeds target]"
                entries.append(Entry(chain[index], chain[index], label))
                previous = index
        else:
            indices = choose_count_indices(len(chain), self.commits_per_chunk, self.target_chunks)
            entries = []
            previous = -1
            for number, index in enumerate(indices, start=1):
                count = index - previous
                label = f"checkpoint {number}/{len(indices)} ({count} commit(s))"
                entries.append(Entry(chain[index], chain[index], label))
                previous = index
        if not entries or entries[-1].result_sha != tip:
            entries.append(Entry(tip, tip, "final commit"))
        self.cache[tip] = entries
        return entries


def build_plans(repo: GitRepo, planner: ChunkPlanner, include_tags: bool) -> list[Plan]:
    branch_refs = repo.refs("refs/heads")
    tag_refs = repo.refs("refs/tags") if include_tags else []
    branch_tips = {ref: repo.rev_parse(ref, commit=True) for ref in branch_refs}
    plans: list[Plan] = []

    print(f"Planning {len(branch_refs)} branch(es)...", file=sys.stderr, flush=True)
    for ref in branch_refs:
        print(f"  planning {ref}", file=sys.stderr, flush=True)
        plans.append(Plan(ref, planner.plan(branch_tips[ref]), f"Branch {ref}", history_tip=branch_tips[ref]))

    if tag_refs:
        print(f"Planning {len(tag_refs)} tag(s)...", file=sys.stderr, flush=True)
    for ref in tag_refs:
        print(f"  planning {ref}", file=sys.stderr, flush=True)
        tag_oid = repo.rev_parse(ref)
        try:
            tag_commit = repo.rev_parse(ref, commit=True)
        except GitError:
            plans.append(Plan(ref, [Entry(ref, tag_oid, "tag object")], f"Tag {ref}"))
            continue

        reachable_from_branch = any(repo.is_ancestor(tag_commit, tip) for tip in branch_tips.values())
        if reachable_from_branch:
            entries = [Entry(ref, tag_oid, "tag ref")]
        else:
            # Unique tag history is chunked through the tag ref. For annotated
            # tags, a final ref push restores the tag object afterward.
            entries = list(planner.plan(tag_commit))
            if tag_oid != tag_commit:
                entries.append(Entry(ref, tag_oid, "annotated tag object"))
        plans.append(Plan(ref, entries, f"Tag {ref}", history_tip=tag_commit))

    return plans


def push_entry(
    repo: GitRepo,
    remote: str,
    ref: str,
    entry: Entry,
    expected: str,
    ssh_agent: Optional[SSHAgentManager] = None,
    tuning: Optional[PushTuning] = None,
) -> None:
    if ssh_agent is not None:
        ssh_agent.ensure()
    lease = f"--force-with-lease={ref}:{expected}"
    print(f"  {entry.label} -> {ref}", flush=True)
    command = ["git", "-C", repo.path]
    if tuning is not None:
        if tuning.pack_threads is not None:
            command.extend(["-c", f"pack.threads={tuning.pack_threads}"])
        if tuning.compression_level is not None:
            command.extend(["-c", f"core.compression={tuning.compression_level}"])
    command.extend(["push", "--progress", lease, remote, f"{entry.source}:{ref}"])
    proc = subprocess.run(command)
    if proc.returncode != 0:
        raise PushFailed(
            f"Push failed for {ref}. The remote should still be at {expected or '<ref does not exist>'}. "
            "Fix the SSH/network error and rerun the same command; completed checkpoints "
            "are detected automatically."
        )


def is_object_id(value: str) -> bool:
    return len(value) in (40, 64) and all(char in "0123456789abcdefABCDEF" for char in value)


def adjusted_resume_start(repo: GitRepo, plan: Plan, current: str) -> Optional[int]:
    """Allow a changed plan to resume only from a proven ancestor checkpoint."""
    if not plan.history_tip or not repo.is_ancestor(current, plan.history_tip):
        return None
    for index, entry in enumerate(plan.entries):
        if is_object_id(entry.source) and repo.is_ancestor(current, entry.result_sha):
            return index
    # A direct tag-ref plan has no commit entries; its final tag push is safe
    # when the current tag target is an ancestor of the desired commit.
    if plan.entries and all(not is_object_id(entry.source) for entry in plan.entries):
        return 0
    return None


def process_plan(
    repo: GitRepo,
    remote: str,
    plan: Plan,
    verify: bool,
    ssh_agent: Optional[SSHAgentManager] = None,
    tuning: Optional[PushTuning] = None,
) -> None:
    current = repo.remote_sha(remote, plan.ref)
    start = 0
    if current:
        matches = [i for i, entry in enumerate(plan.entries) if entry.result_sha == current]
        if matches:
            start = matches[-1] + 1
        else:
            adjusted = adjusted_resume_start(repo, plan, current)
            if adjusted is None:
                raise GitError(
                    f"Remote {plan.ref} is at {current}, which is not in the automatic plan and "
                    "is not a proven ancestor of the desired history. Refusing to overwrite it."
                )
            start = adjusted
            print(f"Adjusting resume point for {plan.ref} from existing checkpoint {current}")
        if start >= len(plan.entries):
            print(f"Already up to date: {plan.ref}")
            return
        if matches:
            print(f"Resuming {plan.ref} after {current}")

    print(f"{plan.description}: {len(plan.entries)} push(es) planned")
    for index in range(start, len(plan.entries)):
        entry = plan.entries[index]
        push_entry(repo, remote, plan.ref, entry, current, ssh_agent, tuning)
        current = entry.result_sha

    if verify:
        actual = repo.remote_sha(remote, plan.ref)
        if actual != current:
            raise GitError(f"Verification failed for {plan.ref}: expected {current}, found {actual or '<missing>'}")
    print(f"Finished: {plan.ref} is at {current}")


def configure_ssh_keepalive() -> None:
    """Keep long SSH transfers alive without changing host-key verification."""
    options = (
        "-o ServerAliveInterval=30 -o ServerAliveCountMax=6 "
        "-o TCPKeepAlive=yes -o ConnectionAttempts=3"
    )
    existing = os.environ.get("GIT_SSH_COMMAND")
    os.environ["GIT_SSH_COMMAND"] = f"{existing} {options}" if existing else f"ssh {options}"


def validate_remote(repo: GitRepo, remote: str) -> None:
    if not remote or remote.startswith("-") or any(char.isspace() for char in remote):
        raise GitError(f"Invalid Git remote name: {remote!r}")
    proc = repo.git(["config", "--get", f"remote.{remote}.url"], check=False)
    if proc.returncode != 0:
        raise GitError(
            f"Git remote '{remote}' does not exist or has no URL. Set it with: "
            f"git -C \"{repo.path}\" remote add {remote} git@github.com:OWNER/REPOSITORY.git"
        )
    url = proc.stdout.strip()
    if not (url.startswith("git@github.com:") or url.startswith("ssh://git@github.com/")):
        raise GitError(
            f"Remote '{remote}' must use GitHub SSH. Found: {url}\n"
            f"Set it with: git -C \"{repo.path}\" remote set-url {remote} "
            "git@github.com:OWNER/REPOSITORY.git"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fast, resumable whole-repository pushes to GitHub over SSH."
    )
    parser.add_argument("repo_dir", help="Path to the local Git repository")
    parser.add_argument("--remote", default="origin", help="Git remote name (default: origin)")
    parser.add_argument(
        "--planner",
        choices=("size", "commits"),
        default="commits",
        help="commits: fast commit-count planning (default); size: one-pass object-size planning",
    )
    parser.add_argument("--chunk-mb", type=int, default=None, help="Target MiB per push in size mode (default: 128)")
    parser.add_argument(
        "--commits-per-chunk",
        type=int,
        default=None,
        help="Fixed commits per push in commits mode (default: about 10 pushes per branch)",
    )
    parser.add_argument(
        "--target-chunks",
        type=int,
        default=None,
        help="Target pushes per branch/history in commits mode (default: 10)",
    )
    parser.add_argument("--ssh-key", default=None, help="Private key to add to ssh-agent (default: auto-detect)")
    parser.add_argument("--no-ssh-agent", action="store_true", help="Disable automatic SSH agent setup")
    parser.add_argument("--no-ssh-keepalive", action="store_true", help="Disable SSH keepalive options")
    parser.add_argument("--pack-threads", type=int, default=None, help="Optional Git pack.threads override")
    parser.add_argument("--compression-level", type=int, default=None, help="Optional Git core.compression level (0-9)")
    parser.add_argument("--check-large-files", action="store_true", help="Scan pushed history for oversized blobs")
    parser.add_argument("--large-file-limit-mb", type=int, default=100, help="Blob size limit in MiB (default: 100)")
    parser.add_argument("--large-file-action", choices=("error", "warn"), default="error", help="Action when an oversized blob is found")
    parser.add_argument("--dry-run", action="store_true", help="Plan locally without network or pushes")
    parser.add_argument("--no-tags", action="store_true", help="Do not push tags")
    parser.add_argument("--no-verify", action="store_true", help="Skip post-push remote verification")
    args = parser.parse_args()

    chunk_mb = args.chunk_mb if args.chunk_mb is not None else 128
    if chunk_mb <= 0:
        parser.error("--chunk-mb must be greater than zero")
    if args.commits_per_chunk is not None and args.commits_per_chunk <= 0:
        parser.error("--commits-per-chunk must be greater than zero")
    if args.target_chunks is not None and args.target_chunks <= 0:
        parser.error("--target-chunks must be greater than zero")
    if args.planner == "commits" and args.target_chunks is not None and args.commits_per_chunk is not None:
        parser.error("Use either --target-chunks or --commits-per-chunk, not both")
    if args.planner == "size" and args.target_chunks is not None:
        parser.error("--target-chunks is only used with --planner commits")
    if args.planner == "commits" and args.chunk_mb is not None:
        parser.error("--chunk-mb is only used with --planner size")
    if args.planner == "size" and args.commits_per_chunk is not None:
        parser.error("--commits-per-chunk is only used with --planner commits")
    if args.pack_threads is not None and not 0 <= args.pack_threads <= 64:
        parser.error("--pack-threads must be between 0 and 64")
    if args.compression_level is not None and not 0 <= args.compression_level <= 9:
        parser.error("--compression-level must be between 0 and 9")
    if args.large_file_limit_mb <= 0:
        parser.error("--large-file-limit-mb must be greater than zero")

    planner: Optional[ChunkPlanner] = None
    ssh_agent: Optional[SSHAgentManager] = None
    tuning: Optional[PushTuning] = None
    try:
        repo = GitRepo(args.repo_dir)
        validate_remote(repo, args.remote)
        if args.check_large_files:
            check_large_files(repo, args.large_file_limit_mb, args.large_file_action)
        if not args.no_ssh_keepalive and not args.dry_run:
            configure_ssh_keepalive()
        if args.pack_threads is not None or args.compression_level is not None:
            tuning = PushTuning(args.pack_threads, args.compression_level)
        planner = ChunkPlanner(repo, args.planner, chunk_mb, args.commits_per_chunk, args.target_chunks)
        if not args.no_ssh_agent:
            ssh_agent = SSHAgentManager(args.ssh_key)
        plans = build_plans(repo, planner, not args.no_tags)
        if not plans:
            print("No local branches or tags to push.")
            return 0
        if args.dry_run:
            print(f"Dry run: {len(plans)} ref(s), planner={args.planner}.")
            for plan in plans:
                print(f"{plan.description}: {plan.ref} ({len(plan.entries)} push(es))")
                for entry in plan.entries:
                    print(f"  {entry.label}: {entry.source} -> {entry.result_sha}")
            print("No network or push performed.")
            return 0
        for plan in plans:
            process_plan(repo, args.remote, plan, not args.no_verify, ssh_agent, tuning)
        suffix = "" if args.no_verify else " and verified"
        print(f"All requested local branches and tags have been pushed{suffix}.")
        return 0
    except (GitError, PushFailed, OSError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Rerun the same command to resume from the last completed checkpoint.", file=sys.stderr)
        return 130
    finally:
        try:
            if planner is not None:
                planner.close()
        finally:
            if ssh_agent is not None:
                ssh_agent.close()


if __name__ == "__main__":
    sys.exit(main())
