"""Run recovery regressions with isolated, socket-only PostgreSQL and Redis."""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import redis


def run_checks(env: dict[str, str]) -> int:
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_quick_durability.py",
            "tests/test_quota_script.py",
            "tests/test_migration_history.py",
        ],
        env=env,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ci-redis",
        action="store_true",
        help="Use database 13 of the disposable Redis service in the CI job.",
    )
    args = parser.parse_args()
    pg = Path(subprocess.check_output(["pg_config", "--bindir"], text=True).strip())
    with tempfile.TemporaryDirectory(prefix="mt-db-", dir="/tmp") as root:
        data = Path(root) / "pg"
        sock = root + "/redis.sock"
        env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
        for name in (
            "METTLE_REDIS_URL",
            "REDIS_URL",
            "METTLE_DATABASE_URL",
            "DATABASE_URL",
        ):
            env.pop(name, None)
        env.update(METTLE_TEST_SOCKET_DIR=root, METTLE_TEST_REDIS_URL=f"unix://{sock}")
        subprocess.run(
            [
                pg / "initdb",
                "-D",
                data,
                "--auth-local=peer",
                "--auth-host=reject",
                "--no-locale",
                "--encoding=UTF8",
            ],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        ctl = [str(pg / "pg_ctl"), "-w", "-D", str(data)]
        subprocess.run(
            [*ctl, "-l", root + "/pg.log", "-o", f"-k {root} -h ''", "start"],
            env=env,
            check=True,
        )
        try:
            if args.ci_redis:
                env["METTLE_TEST_REDIS_URL"] = "redis://127.0.0.1:6379/13"
                return run_checks(env)
            server = subprocess.Popen(
                [
                    "redis-server",
                    "--port",
                    "0",
                    "--unixsocket",
                    sock,
                    "--unixsocketperm",
                    "700",
                    "--dir",
                    root,
                    "--save",
                    "",
                    "--appendonly",
                    "no",
                ],
                env=env,
                stdout=subprocess.DEVNULL,
            )
            try:
                deadline = time.monotonic() + 20
                while not Path(sock).exists():
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Disposable Redis failed to start")
                    time.sleep(0.05)
                return run_checks(env)
            finally:
                if server.poll() is None and Path(sock).exists():
                    with redis.Redis(unix_socket_path=sock, socket_timeout=5) as client:
                        client.shutdown(nosave=True)
                server.wait(timeout=15)
        finally:
            subprocess.run([*ctl, "stop", "-m", "fast"], env=env, check=True)


if __name__ == "__main__":
    raise SystemExit(main())
