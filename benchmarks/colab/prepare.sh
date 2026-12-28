#!/usr/bin/env bash
# Inside a fresh x86-64 Colab GPU runtime with the payload already extracted.
set -euo pipefail
cd "$(dirname "$0")/../.."
sha256sum -c --quiet PAYLOAD
test -r /usr/lib64-nvidia/libEGL_nvidia.so.0 || { echo 'NVIDIA headless library unavailable' >&2; exit 1; }
# Select Colab's existing headless NVIDIA ICD for the two Blood processes only.
printf '%s\n' '{"file_format_version":"1.0.1","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.4.312"}}' > egl.json
cat >vulkan.env <<EOF
export VK_LIBDIR=/usr/lib64-nvidia
export VK_DRIVER_FILES=$PWD/egl.json
EOF
for app in anysim matchbench; do
    mv "build/$app" "build/$app.bin"
    install -m 755 benchmarks/colab/blood.sh "build/$app"
done
mkdir -p info
build/anysim device | tee info/device.json
nvidia-smi --query-gpu=name,driver_version,memory.total,utilization.gpu,compute_cap,clocks.max.sm --format=csv | tee info/gpu.txt
nvidia-smi --query-compute-apps=process_name,used_memory --format=csv | tee info/idle.txt
uv venv --system-site-packages -p "$(command -v python)" /content/venv
uv pip install --python /content/venv/bin/python --no-deps 'mujoco-core==4.2.0' 'mujoco-warp==4.2.0' \
    'warp-lang==1.20.1' 'genesis-world==1.7.0' 'quadrants==1.6.0'
uv pip install --python /content/venv/bin/python 'mujoco-warp==4.2.0' 'genesis-world==1.7.0' \
    'numpy==2.5.5' 'quadrants==1.6.0'
uv pip freeze --python /content/venv/bin/python | grep -E '^[[:alnum:]_.-]+==[[:alnum:].+-]+$' >info/pinned.txt
export PATH="/content/venv/bin:$PATH"
python - <<'PY'
import json, torch, warp as wp
wp.init()
name = json.load(open("info/device.json"))["name"]
assert wp.get_device("cuda:0").name == torch.cuda.get_device_name(0) == name
assert torch.version.hip is None
print("Vulkan and CUDA", name)
PY
