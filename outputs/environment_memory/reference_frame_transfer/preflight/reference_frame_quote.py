"""Refresh the 45-minute Vast quote. Launch is a separate, approved operation."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from time import time

label = "predictive_map_frame_163"
work = Path(__file__).resolve().parent


def vast(parts, *, safe_error=False):
    r = subprocess.run(["vastai", *parts, "--raw"], capture_output=True, text=True, timeout=35)
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        if safe_error:
            messages = [x for x in r.stdout.splitlines() if re.match(r"^Failed with error \d{3}:", x)]
            return {"failure": [re.sub(r"[A-Za-z0-9_+/=-]{28,}", "[redacted]", s)[:200] for s in messages]}
        raise RuntimeError(f"Vast query did not return JSON for {parts[:2]}") from None


def offers():
    rows = vast(["search", "offers",
                 "num_gpus=1 gpu_name=RTX_3060 gpu_ram>=12 cuda_vers>=12.4 reliability>=.99 "
                 "disk_space>=35 direct_port_count>=1 duration>0.04",
                 "--type", "on-demand", "--storage", "35", "--limit", "25", "-o", "dph_total"])
    assert isinstance(rows, list)
    options = []
    for row in rows:
        quote = .75 * row["dph_total"] + max(row["inet_up_cost"], row["inet_down_cost"])
        if (row["gpu_name"] == "RTX 3060" and row["num_gpus"] == 1
                and row["gpu_ram"] >= 12000 and row["dph_base"] <= .0670001
                and quote <= .07 and row["duration"] > 2700):
            options.append(dict(offer=row["id"], host=row["machine_id"], gpu=row["gpu_name"],
                                gpu_hour=row["dph_base"], total_45m=quote))
    return sorted(options, key=lambda r:(r["host"] != 153905,r["total_45m"]))


def launch():
    assert not (work / "rental.json").is_file(), "Existing rental receipt. Check live state first."
    for row in offers()[:3]:
        active = vast(["show","instances"])
        assert isinstance(active,list) and all(r.get("label") != label for r in active)
        print("Live quote",json.dumps(row),flush=True)
        ready = int(time())
        reply = vast(["create", "instance", str(row["offer"]), "--disk", "35",
                      "--image", "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime",
                      "--cancel-unavail", "--direct", "--ssh", "--label", label],safe_error=True)
        if reply.get("success") and reply.get("new_contract"):
            receipt = dict(instance=int(reply["new_contract"]), deadline=ready+2700, label=label,
                           started=ready, quote=row)
            with (work / "rental.json").open("x") as f:
                f.write(json.dumps(receipt,indent=2)+"\n")
            print(json.dumps(receipt),flush=True)
            return
        if not reply.get("failure"):
            raise RuntimeError("Launch response ambiguous. Inspect existing rentals before retrying.")
        print("Provider refused offer", reply["failure"][-1], flush=True)
    raise SystemExit("No approved offer could be rented")


if __name__ == "__main__":
    if sys.argv[1:] == ["quote"]:
        print(datetime.now(timezone.utc).isoformat())
        print(json.dumps(offers()[:8],indent=2))
    elif sys.argv[1:] == ["launch"]:
        launch()
    else:
        raise SystemExit("Specify quote or launch.")
