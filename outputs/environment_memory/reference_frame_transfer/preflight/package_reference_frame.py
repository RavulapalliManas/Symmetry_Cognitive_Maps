"""Package only the registered feature banks and modules used by the scorer."""
from io import BytesIO
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import sys
import tarfile
import zipfile

work = Path(__file__).parent
repo = Path(sys.argv[1]).resolve()
source = "project5_symmetry/analysis/sensory_correspondence"
results = "outputs/environment_memory"
seeds = range(981, 989)
arms = ("conflict_view", "conflict_joint", "aligned_view", "aligned_joint",
        "aligned_now", "reservoir_conflict")
paths = (work / "runtime_sources.txt").read_text().splitlines()
paths += [f"{source}/{name}" for name in ("reference_frame_transfer.py", "recount_reference_frame.py")]
scoring = f"{results}/sensory_correspondence/scoring"
inputs = {f"{scoring}/s4_{seed}_{arm}_{1000 if arm == 'reservoir_conflict' else step}.npz":
          {"arrays.npy"} for seed in seeds for step in (250, 1000) for arm in arms}
assert len(inputs) == 88
inputs[f"{scoring}/s4_design.npz"] = {f"{key}.npy" for key in ("ids", "xy", "mirror", "splits", "cuts", "pairs")}
for folder in ("scores", "replication"):
    inputs[f"{results}/correspondence_objective/{folder}/s4_design.npz"] = {"ids.npy", "pairs.npy"}

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

def put(tar, data, name):
    info = tarfile.TarInfo(name)
    info.mode = 0o644
    info.size = len(data)
    tar.addfile(info, BytesIO(data))

bundle = work / "reference_frame_input.tar"
original = {}
with tarfile.open(bundle, "w") as output:
    for name in sorted(set(paths)):
        path = repo / name
        assert path.is_file() and path.resolve().is_relative_to(repo) and path.suffix == ".py"
        put(output,path.read_bytes(),name)
    for name, keep in sorted(inputs.items()):
        path = repo / name
        original[name] = digest(path)
        buffer = BytesIO()
        with zipfile.ZipFile(path) as inp, zipfile.ZipFile(buffer,"w",compression=zipfile.ZIP_DEFLATED) as dst:
            assert keep <= set(inp.namelist())
            for member in sorted(keep):
                with inp.open(member) as source_file, dst.open(member,"w") as target_file:
                    shutil.copyfileobj(source_file,target_file)
        put(output,buffer.getvalue(),name)
    put(output,(json.dumps(original,indent=2)+"\n").encode(),"original_bank_sha256.json")
    put(output,(work/"requirements-reference-frame.txt").read_bytes(),"requirements-reference-frame.txt")
with tarfile.open(bundle) as packed:
    assert set(packed.getnames()) == set(paths) | set(inputs) | {"original_bank_sha256.json","requirements-reference-frame.txt"}
    assert all(x.isfile() and x.name == str(Path(x.name)) and not x.name.startswith("/") for x in packed.getmembers())
(work/"reference_frame_input.sha256").write_text(f"{digest(bundle)}  {bundle.name}\n")
print(f"Verified {len(paths)} source files, {len(inputs)} selective input files, {bundle.stat().st_size} bytes.")
