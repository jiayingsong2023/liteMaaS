#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/opt/m8-input/engine.whl:/opt/m8-input
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=/tmp/m8-triton
out=/tmp/m8-output
mkdir -p "$out"
python - <<'PY' > "$out/runtime.json"
import hashlib,json,os
from pathlib import Path
import mini_pd_engine.weight_ipc
import torch
torch.cuda.init()
p=torch.cuda.get_device_properties(0)
fd=os.pidfd_open(os.getpid())
os.close(fd)
assert '/opt/m8-input/engine.whl/' in mini_pd_engine.weight_ipc.__file__
print(json.dumps({'gpu':p.name,'visible_devices':torch.cuda.device_count(),'uuid':str(p.uuid),
                  'torch':torch.__version__,'hip':torch.version.hip,
                  'wheel_sha256':hashlib.sha256(Path('/opt/m8-input/engine.whl').read_bytes()).hexdigest(),
                  'pod':os.environ['HOSTNAME'],'arch':p.gcnArchName,'pidfd':True}))
PY
emit_reports() {
    status=$?
    trap - EXIT
python - "$out" <<'PY'
import base64
from pathlib import Path
import sys
for report in sorted(Path(sys.argv[1]).glob('*.json')):
    raw=base64.b64encode(report.read_bytes()).decode()
    for offset in range(0,len(raw),4000):
        print('M8_REPORT',report.name,offset,raw[offset:offset+4000])
print('M8_K3D_REPORTS_COMPLETE')
PY
    exit "$status"
}
trap emit_reports EXIT
pci=/sys/bus/pci/devices/0000:c4:00.0
python /opt/m8-input/run_shared_weights.py --model-dir /models/qwen --source-commit "$M8_SOURCE_COMMIT" \
    --vram-file "$pci/mem_info_vram_used" --gtt-file "$pci/mem_info_gtt_used" --output "$out/weights.json"
