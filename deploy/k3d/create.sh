#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 5 || ( $4 != 2 && $4 != 4 ) || $5 == 0 ]]; then
    echo 'Usage: create.sh CLUSTER MODEL_DIRECTORY KUBECONFIG NODE_COUNT API_PORT' >&2
    exit 2
fi
cluster=$1
model_dir=$(realpath "$2")
config=$3
nodes=$4
port=$5
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
namespace=mini-pd
if [[ -e "$config" ]]; then
    echo "Kubeconfig already exists: $config" >&2
    exit 2
fi
if [[ ! -f "$model_dir/model.safetensors" || ! -c /dev/kfd || ! -c /dev/dri/renderD128 ]]; then
    echo "The model and Radeon device nodes are required." >&2
    exit 2
fi

args=(--volume "$model_dir:/models/qwen:ro@server:0;agent:0")
if [[ $nodes == 4 ]]; then
    args=(--volume "$model_dir:/models/qwen:ro@server:0;agent:0,1")
    args+=(--k3s-node-label 'mini-pd-engine.io/role=gateway@agent:1')
    args+=(--k3s-node-label 'mini-pd-engine.io/role=spare@agent:2')
fi
k3d cluster create "$cluster" --servers 1 --agents "$((nodes-1))" \
    --api-port "127.0.0.1:$port" --no-lb \
    --kubeconfig-update-default=false --kubeconfig-switch-context=false \
    --k3s-arg '--disable=traefik@server:0' --k3s-arg '--disable=servicelb@server:0' \
    --volume '/dev/kfd:/dev/kfd@agent:0' --volume '/dev/dri:/dev/dri@agent:0' \
    --k3s-node-label 'mini-pd-engine.io/role=gpu@agent:0' \
    --k3s-node-label 'mini-pd-engine.io/role=control@server:0' "${args[@]}"
(umask 077; k3d kubeconfig get "$cluster" > "$config")
# Some versions of k3d record port zero when extracting a no-load-balancer kubeconfig.
kubectl --kubeconfig "$config" config set-cluster "k3d-$cluster" --server "https://127.0.0.1:$port"
kubectl --kubeconfig "$config" create namespace "$namespace"
k3d image import -c "$cluster" rocm/k8s-device-plugin:1.31.0.10
kubectl --kubeconfig "$config" -n "$namespace" apply -f "$script_dir/amd-device-plugin.yaml"
kubectl --kubeconfig "$config" -n "$namespace" rollout status ds/amd-device-plugin --timeout=120s
