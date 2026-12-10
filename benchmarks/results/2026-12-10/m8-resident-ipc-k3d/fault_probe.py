"""Kill the mapped resident Decode process on the single-GPU host."""
import argparse
import asyncio
from contextlib import aclosing
import json
import os
from pathlib import Path
import signal

from mini_pd_engine.remote.distributed import DeviceBudget, DistributedController
from mini_pd_engine.tokenizer import MODEL_REVISION, load_tokenizer
from run_baseline import exact_prompt
from run_resident_ipc import child, idle, ready


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    addresses = ("127.0.0.1:55161", "127.0.0.1:55162")
    command = ("-m", "mini_pd_engine.remote.cli", "--model-dir", args.model_dir, "serve-pair",
               "--prefill-port", "55161", "--decode-port", "55162", "--kv-transport", "hip-ipc",
               "--kv-mib", "32", "--prefill-chunk-tokens", "512", "--token-budget", "512")
    budget = DeviceBudget(*(x * 1024**2 for x in (8192, 5120, 32, 32, 64)))
    _, ids = exact_prompt(load_tokenizer(args.model_dir), 1024)

    async with child(*command) as supervisor:
        before = await ready(addresses, supervisor)
        async with DistributedController(*addresses, budget=budget, model_revision=MODEL_REVISION) as controller:
            async with aclosing(controller.generate(ids, max_new_tokens=32)) as events:
                await anext(events)
                mapped = await controller.describe()
                assert all(s.active_ipc_slabs == 1 and s.ipc_slab_bytes for s in mapped)
                children = Path(f"/proc/{supervisor.pid}/task/{supervisor.pid}/children").read_text().split()
                roles = {}
                for pid in children:
                    cli = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                    roles[cli[cli.index(b"--role") + 1].decode()] = int(pid)
                assert roles.keys() == {"prefill", "decode"}
                os.kill(roles["decode"], signal.SIGKILL)
                code = await asyncio.wait_for(supervisor.wait(), 20)
                assert code != 0
                assert all(not Path(f"/proc/{pid}").exists() for pid in roles.values())

    async with child(*command) as supervisor:
        after = await ready(addresses, supervisor)
        assert all(a.executor_epoch != b.executor_epoch for a, b in zip(before, after))
        async with DistributedController(*addresses, budget=budget, model_revision=MODEL_REVISION) as controller:
            events = [event async for event in controller.generate(ids, max_new_tokens=32)]
        assert len(events) == 21 and events[-1].finish_reason == "stop"
        recovered = await idle(addresses, after)
        args.output.write_text(json.dumps({
            "fault": "SIGKILL mapped Decode", "old_pids": roles, "retired_pair_exit_code": code,
            "old_epochs": [s.executor_epoch for s in before], "new_epochs": [s.executor_epoch for s in after],
            "live_slabs_before_kill": {s.role: s.active_ipc_slabs for s in mapped},
            "old_workers_exited": True, "new_pair_tokens": [e.token_id for e in events], "recovery": recovered,
        }, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
