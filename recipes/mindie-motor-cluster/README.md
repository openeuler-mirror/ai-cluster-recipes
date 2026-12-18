# 推理集群部署指导

本文以 openEuler 24.03-LTS-SP3 + 单节点 8×Ascend 950PR 为例，按“基础环境 → MindIE-Motor 镜像 → 部署服务 → 运行 ai_cluster_tui 控制台”的顺序，搭起一套可用的 Kubernetes + MindIE-Motor + vLLM-Ascend 推理环境。

| 组件 | 版本 / 说明 |
| --- | --- |
| 宿主机 | openEuler 24.03-LTS-SP3（aarch64） |
| Docker | 18.x 及以上 |
| NPU | Ascend 950PR × 8 |
| Kubernetes | kubeadm 1.23.0 + Calico 3.24.5 |
| MindCluster | Ascend Docker Runtime、Ascend Device Plugin、ClusterD、Volcano、Infer Operator |
| MindIE-Motor | 3.3.0b1 |
| vLLM-Ascend | 0.32.0rc1 |
| CANN | 9.2.1（镜像内） |
| Python | 镜像内 3.12；宿主机 3.11 及以上（3.8–3.10 可安装 tomli 后使用） |

常用端口：

| 端口 | 用途 |
| --- | --- |
| 31015 | Coordinator 推理入口（NodePort） |
| 31017 → 1027 | Coordinator 观测接口（`/metrics`） |
| 13333 | KV conductor |
| 10000 | 单个引擎的 metrics |
| 50090 | KV store metrics（Pod 内） |

## 1. 基础环境

以下命令以 root 在单节点上执行。

### 1.1 宿主机检查与内核参数

```bash
uname -m
npu-smi info
python3 --version
```

Ascend HDK 驱动按服务器型号从昇腾官方文档安装，确认 `npu-smi info` 正常即可。

```bash
swapoff -a
sed -i 's/^\(.*swap.*\)$/#\1/' /etc/fstab

modprobe br_netfilter
cat >/etc/sysctl.d/k8s.conf <<'EOF'
net.bridge.bridge-nf-call-iptables = 1
net.bridge.bridge-nf-call-ip6tables = 1
net.ipv4.ip_forward = 1
EOF
sysctl --system
sysctl net.bridge.bridge-nf-call-iptables net.ipv4.ip_forward
```

如果 `/etc/sysctl.conf` 里还有 `net.ipv4.ip_forward=0`，需要一并改掉。如系统启用了 firewalld，测试环境可关闭（`systemctl stop firewalld && systemctl disable firewalld`），生产环境按 Kubernetes 要求放行端口。

### 1.2 Docker 与 Ascend Docker Runtime

按 [MindCluster 的 Ascend Docker Runtime 安装章节](https://gitcode.com/Ascend/mind-cluster/blob/master/docs/zh/scheduling/05_developer_guide/00_installation_deployment/00_manual_installation/02_ascend_docker_runtime.md) 安装运行时，aarch64 安装包示例：

```bash
chmod +x Ascend-docker-runtime_<version>_linux-aarch64.run
yes | ./Ascend-docker-runtime_<version>_linux-aarch64.run --install --install-scene=docker
```

安装后确认 `/etc/docker/daemon.json` 至少包含以下配置（安装包可能已生成，按需合并）：

```json
{
  "default-runtime": "ascend",
  "exec-opts": ["native.cgroupdriver=systemd"],
  "insecure-registries": [
    "registry.cn-hangzhou.aliyuncs.com",
    "swr.cn-north-4.myhuaweicloud.com"
  ]
}
```

```bash
systemctl daemon-reload
systemctl restart docker
docker info | grep -E "Default Runtime|Cgroup Driver"
```

需要镜像加速或代理时，按官方文档在 `daemon.json` 中补充。

### 1.3 Kubernetes 1.23.0 + Calico 3.24.5

官方提供了自动安装脚本（[deployment_script](https://gitcode.com/Ascend/MindIE-Motor/tree/master/docs/zh/user_guide/deployment/k8s/deployment_script)）；下面是单节点手动步骤。

```bash
cat >/etc/yum.repos.d/kubernetes.repo <<'EOF'
[kubernetes]
name=Kubernetes
baseurl=https://mirrors.aliyun.com/kubernetes/yum/repos/kubernetes-el7-aarch64/
enabled=1
gpgcheck=0
EOF

dnf install -y kubelet-1.23.0-00 kubeadm-1.23.0-00 kubectl-1.23.0-00
```

初始化单节点集群（`NODE_IP` 取主网卡 IP）：

```bash
NODE_IP=$(hostname -I | awk '{print $1}')

kubeadm config images pull \
  --image-repository registry.cn-hangzhou.aliyuncs.com/google_containers \
  --kubernetes-version v1.23.0

kubeadm init \
  --image-repository registry.cn-hangzhou.aliyuncs.com/google_containers \
  --kubernetes-version v1.23.0 \
  --pod-network-cidr=192.168.0.0/16 \
  --apiserver-advertise-address=$NODE_IP \
  --ignore-preflight-errors=Swap

mkdir -p $HOME/.kube
cp -f /etc/kubernetes/admin.conf $HOME/.kube/config
chown $(id -u):$(id -g) $HOME/.kube/config
```

安装 Calico 3.24.5：

```bash
for c in node cni kube-controllers; do
  docker pull swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/calico/${c}:v3.24.5-linuxarm64
  docker tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/calico/${c}:v3.24.5-linuxarm64 calico/${c}:v3.24.5
done

curl -L -k -o /root/calico.yaml https://docs.projectcalico.org/v3.24/manifests/calico.yaml
```

查看主网卡名，然后编辑 `/root/calico.yaml`：

```bash
ip route | grep default
```

在 calico-node 容器的环境变量列表里、`CALICO_IPV4POOL_IPIP` 上方加入（示例以 `enp.*` 匹配）：

```yaml
- name: IP_AUTODETECTION_METHOD
  value: "interface=enp.*"
```

应用并允许单节点调度：

```bash
kubectl apply -f /root/calico.yaml
kubectl taint nodes --all node-role.kubernetes.io/master-
```

确认节点 Ready、Calico 和 CoreDNS 正常：

```bash
kubectl get nodes
kubectl get pods -A
```

### 1.4 MindCluster 组件

单节点同时是管理节点和计算节点，需要安装 MindCluster 全部组件。Ascend Docker Runtime 已在 1.2 安装，其余按 [MindCluster 集群调度用户指南](https://gitcode.com/Ascend/mind-cluster) 安装：

| 组件 | 安装章节 |
| --- | --- |
| 安装前准备（用户、日志目录、镜像、命名空间） | [01_preparing_for_installation.md](https://gitcode.com/Ascend/mind-cluster/blob/master/docs/zh/scheduling/05_developer_guide/00_installation_deployment/00_manual_installation/01_preparing_for_installation.md) |
| Ascend Device Plugin | [04_ascend_device_plugin.md](https://gitcode.com/Ascend/mind-cluster/blob/master/docs/zh/scheduling/05_developer_guide/00_installation_deployment/00_manual_installation/04_ascend_device_plugin.md) |
| Volcano | [05_volcano.md](https://gitcode.com/Ascend/mind-cluster/blob/master/docs/zh/scheduling/05_developer_guide/00_installation_deployment/00_manual_installation/05_volcano.md) |
| Infer Operator | [07_infer_operator.md](https://gitcode.com/Ascend/mind-cluster/blob/master/docs/zh/scheduling/05_developer_guide/00_installation_deployment/00_manual_installation/07_infer_operator.md) |
| ClusterD | [06_clusterd.md](https://gitcode.com/Ascend/mind-cluster/blob/master/docs/zh/scheduling/05_developer_guide/00_installation_deployment/00_manual_installation/06_clusterd.md) |

单节点安装 Volcano 时，应用 YAML 前需要把 `volcano-v<version>.yaml` 中的 `useClusterInfoManager` 改为 `"false"`（官方环境准备中的说明）。

安装完成后确认：

```bash
NODE=$(kubectl get nodes -o jsonpath='{.items[0].metadata.name}')

kubectl get pods -A
kubectl api-resources | grep -i inferservice
kubectl describe node $NODE | grep -i 'huawei.com/npu'
```

Ascend 950 系列的 NPU 资源名为 `huawei.com/npu`。

### 1.5 配置节点标签

单节点同时打上管理节点和计算节点标签：

```bash
NODE=$(kubectl get nodes -o jsonpath='{.items[0].metadata.name}')

kubectl label node $NODE masterselector=dls-master-node --overwrite
kubectl label node $NODE node-role.kubernetes.io/worker=worker --overwrite
kubectl label node $NODE workerselector=dls-worker-node --overwrite
kubectl label node $NODE host-arch=huawei-arm --overwrite
kubectl label node $NODE accelerator=huawei-npu --overwrite
kubectl label node $NODE accelerator-type=850-Atlas-8p-8 --overwrite
kubectl label node $NODE nodeDEnable=on --overwrite
```

> `accelerator-type` 按实际形态填写：普通集群为 `850-Atlas-8p-8`；Atlas 850 风冷超节点为 `850-SuperPod-Atlas-8`；Atlas 950 SuperPoD 液冷超节点为 `950-SuperPod-Atlas-8`。

## 2. 构建 MindIE-Motor 镜像

Dockerfile 位于 openeuler-docker-images 仓库：

`AI/mindie-motor/3.3.0b1-vllm_ascend0.32.0rc1-a5-python3.12/24.03-lts-sp4/Dockerfile`

```bash
git clone --depth 1 https://atomgit.com/openeuler/openeuler-docker-images.git

cd openeuler-docker-images/AI/mindie-motor/3.3.0b1-vllm_ascend0.32.0rc1-a5-python3.12/24.03-lts-sp4

docker build --network=host \
  -t mindie-motor:3.3.0b1-vllm_ascend0.32.0rc1-a5-python3.12-oe2403sp4 .
```

构建需要访问 quay.io（基础镜像）、gitcode.com（MindIE-Motor 源码）和 repo.huaweicloud.com（Python 包）；有代理时按 Dockerfile 中的 build arg 配置。

```bash
docker images | grep mindie-motor
```

多节点部署时还需要 `docker save` 后拷贝到每个节点 `docker load`；单节点不需要。

## 3. 部署 MindIE-Motor

### 3.1 从镜像取部署脚本

```bash
IMAGE=mindie-motor:3.3.0b1-vllm_ascend0.32.0rc1-a5-python3.12-oe2403sp4

mkdir -p /home/examples
cid=$(docker create "$IMAGE")
docker cp "$cid:/tmp/motor/examples/." /home/examples/
docker rm "$cid"

ls /home/examples/deployer/deploy.py
```

`/home/examples` 与 `ai_cluster_tui/config.toml` 的默认 `deploy_dir` 一致；如果使用 `/examples`，需同步修改控制台配置。

### 3.2 准备 user_config.json 和 env.json

将 `config/` 下的 `user_config.json`、`env.json` 拷到 `/home/examples/config/`（在本文档所在目录执行）：

```bash
mkdir -p /home/examples/config
cp config/user_config.json config/env.json /home/examples/config/
```

> **验证范围**：本文提供的 `config/` 配置仅在本文档第 1 节列出的环境（openEuler 24.03-LTS-SP3 aarch64、Kubernetes 1.23.0 + Calico 3.24.5、单节点 8×Ascend 950PR）和镜像版本（MindIE-Motor 3.3.0b1、vLLM-Ascend 0.32.0rc1、CANN 9.2.1）上完成验证；更换宿主机 OS、Kubernetes / MindCluster 版本或镜像标签时，字段含义和默认值可能不同，需按实际环境调整后重新验证。

部署前核对以下字段：

| 文件 | 字段 | 要求 |
| --- | --- | --- |
| `user_config.json` | `motor_deploy_config.image_name` | 使用自行构建的镜像时，改为第 2 节构建出的镜像名/标签（示例配置当前指向 AscendHub 官方镜像） |
| | `motor_deploy_config.job_id` | Kubernetes namespace，默认 `mindie-motor`；与 `ai_cluster_tui/config.toml` 的 `namespace` 一致 |
| | `motor_deploy_config.hardware_type` | `Ascend950` |
| | `motor_deploy_config.weight_mount_path` | 模型权重在宿主机的挂载目录，示例为 `/mnt/sp4-home/weights/DeepSeek-V4-Flash-0731/` |
| | `engine_config.model`（prefill / decode 两处） | 容器内模型路径，位于 `weight_mount_path` 下，示例为 `/mnt/sp4-home/weights/DeepSeek-V4-Flash-0731/` |
| | `engine_config.served_model_name`（两处） | 模型名，示例为 `deepseek_v4_flash`，需与 `ai_cluster_tui/config.toml` 的 `model_id` 一致 |
| | `p_instances_num`、`d_instances_num`、`single_p_instance_pod_num`、`single_d_instance_pod_num`、`p_pod_npu_num`、`d_pod_npu_num` | 单节点 8 卡下，P/D 占用卡数合计不超过 8：`p_instances_num × single_p_instance_pod_num × p_pod_npu_num + d_instances_num × single_d_instance_pod_num × d_pod_npu_num ≤ 8`。示例配置为 1P1D、每实例 2 卡，并通过 HPA 允许扩到 2P2D |
| | `scaling_policy` | prefill / decode 的 HPA 配置；示例中 min_replicas=1、max_replicas=2 |
| `env.json` | `motor_common_env.CANN_INSTALL_PATH` | 默认 `/usr/local/Ascend` |
| | `motor_common_env.MOTOR_LOG_ROOT_PATH` | 日志根目录，默认 `/root/ascend/log` |
| | `motor_engine_prefill_env`、`motor_engine_decode_env` | 引擎环境变量，保持配置提供值 |

示例配置同时开启了 KV 池化与 KV Cache 亲和调度（`kv_cache_store_config.enable=true`）。

若使用同目录提供的两份配置，通常只需要核对 `image_name`、模型路径和 `served_model_name`。

### 3.3 安装依赖并启动服务

```bash
python3 -m pip install \
  -i https://repo.huaweicloud.com/repository/pypi/simple \
  -r /home/examples/deployer/requirements.txt

kubectl create namespace mindie-motor

cd /home/examples/deployer
python3 deploy.py --config_dir ../config/ --dry-run
python3 deploy.py --config_dir ../config/
```

部署结束时日志中应出现 `all deploy end.` 和 `Deploy complete.`。

如果安全预检提示 TLS / API Key 未配置，生产环境按官方文档完成配置；隔离测试环境可以追加 `--skip-check`：

```bash
python3 deploy.py --config_dir ../config/ --skip-check
```

### 3.4 查看状态和验证推理

```bash
kubectl get pods -n mindie-motor -o wide
```

典型 Pod（实例数或每实例 Pod 数不为 1 时，名称中的序号会变化；启用 KV 亲和调度、KV 池化时还会出现 kv-store、kv-conductor 相关 Pod）：

| Pod | 说明 |
| --- | --- |
| `vllm-0-controller-0-<hash>` | Controller |
| `vllm-0-coordinator-0-<hash>` | Coordinator |
| `vllm-0-prefill-0-0` | Prefill |
| `vllm-0-decode-0-0` | Decode |

推理验证：

```bash
curl -s http://<节点IP>:31015/v1/models

curl -sS -X POST http://<节点IP>:31015/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek_v4_flash",
    "messages": [{"role": "user", "content": "who are you?"}],
    "max_tokens": 16,
    "stream": true
  }'
```

返回 `Service is not available` 表示 P/D 或 Coordinator 尚未就绪，等待后重试并查看 Pod 日志。

卸载服务：

```bash
cd /home/examples/deployer
bash delete.sh mindie-motor
```

## 4. 运行 ai_cluster_tui 控制台

### 4.1 准备工作

```bash
git clone https://atomgit.com/openeuler/ai-cluster-recipes.git
cd ai-cluster-recipes/ai_cluster_tui

kubectl get nodes
```

控制台还会调用 `npu-smi`、`docker`、`hostname`，需要保证当前用户可执行这些命令。非 root 用户请先配置可用的 kubectl 凭据（例如 `export KUBECONFIG=/etc/kubernetes/admin.conf`）。

### 4.2 修改 config.toml

至少核对以下字段（其余字段保持默认即可；如果部署时改了资源名称，按实际值修改）：

```toml
namespace = "mindie-motor"
coordinator_host = "<节点IP>"
model_id = "<user_config.json 中的 served_model_name>"
tokenizer_path = "<user_config.json 中的 engine_config.model>"
deploy_dir = "/home/examples/deployer"
deploy_config_dir = "/home/examples/config"
```

按部署实际核对：

| 字段 | 取值 |
| --- | --- |
| `namespace` | 与 `user_config.json` 的 `job_id` 一致 |
| `coordinator_host` | 节点 IP，不要使用示例值 `192.0.2.10` |
| `model_id` | 与 `user_config.json` 的 `served_model_name` 一致 |
| `tokenizer_path` | 与 `user_config.json` 的 `engine_config.model` 一致，供 `autoscale.py`、`benchmark.py` 使用 |
| `inferservice_set`、`inferservice_set_crd` | 默认 `vllm`、`inferservicesets.mindcluster.huawei.com`；需与集群中的 InferServiceSet 一致 |
| `prefill_pod` | 默认 `vllm-0-prefill-0-0`；可在 `kubectl get pods -n <namespace>` 中确认 |
| `prefill_scaler`、`decode_scaler` | 仅 `autoscale.py` 使用；从 `kubectl get hpa -n <namespace>` 取实际 HPA 名 |
| `conductor_service`、`coordinator_deployment` | 仅 `kv_affinity.py` 使用；默认值见 `config.toml` |
| `coordinator_port`、`engine_metrics_port`、`conductor_port` | 默认 `31015`、`10000`、`13333` |
| `observability_url` | 默认 `http://127.0.0.1:31017/metrics`，配合下面的 port-forward 使用 |
| `kv_store_metrics_url` | 默认 `http://127.0.0.1:50090/metrics`，由 `mooncake_pool.py` 在 kv-store Pod 内访问 |
| `deploy_dir`、`deploy_config_dir`、`deploy_log` | 按实际路径修改；默认值对应本文的 `/home/examples` 布局 |

### 4.3 转发观测端口

控制台默认从本机 `127.0.0.1:31017` 读取 Coordinator 观测指标。另开一个终端保持端口转发：

```bash
kubectl port-forward -n mindie-motor deploy/vllm-0-coordinator-0 31017:1027
```

如果部署生成的 coordinator Deployment 名不是 `vllm-0-coordinator-0`，用 `kubectl get deploy -n mindie-motor | grep coordinator` 确认后替换。也可以不转发，直接把 `config.toml` 的 `observability_url` 改为 `http://<节点IP>:31017/metrics`（Coordinator 观测 NodePort 默认 31017）。

### 4.4 启动控制台

```bash
cd ai-cluster-recipes/ai_cluster_tui
python3 main.py --lang zh
```

- 交互操作：方向键选择，Enter 进入，q 退出。
- 无交互环境可以先渲染一帧确认取数正常：`python3 main.py --snapshot --lang zh`。
- 环境检查、节点信息（每卡 AI 核利用率、HBM、驻留实例）、特性选择、状态栏正常显示即表示控制台已连通集群。
- 控制台里的“启动服务”会以 `--skip-check` 调用 `deploy.py`，依赖上面的 `deploy_dir` 和 `deploy_config_dir`；仅在测试环境或已完成安全配置的环境使用。

其他工具 `autoscale.py`、`benchmark.py`、`kv_affinity.py`、`mooncake_pool.py` 的前置条件和用法见 [ai_cluster_tui/README.md](../../ai_cluster_tui/README.md)。这些工具会变更集群状态，只在测试 namespace 中使用，`kv_affinity.py` 退出时会恢复 `minReplicas=1`。

## 5. 常见问题

| 现象 | 排查方向 |
| --- | --- |
| `deploy.py` 提示 `Deployment pre-check requires attention` | 未配置推理 TLS / API Key；生产环境按官方“部署前安全预检”配置，隔离测试环境可加 `--skip-check` |
| Pod Pending | 检查节点标签（`accelerator`、`accelerator-type`、`workerselector`）、`huawei.com/npu` 资源是否为 8、Volcano 是否运行 |
| 服务起不来 / 找不到 InferServiceSet | 确认 Infer Operator 已安装：`kubectl api-resources \| grep -i inferservice` |
| 返回 `Service is not available` | P/D 或 Coordinator 尚未就绪，等模型加载完成并查看 Pod 日志 |
| 控制台取不到节点或 Pod 信息 | 确认当前用户的 `KUBECONFIG`、`kubectl` 权限，以及 `npu-smi`、`docker` 在 PATH 中 |
| `kubectl port-forward` 报找不到 Deployment | `kubectl get deploy -n mindie-motor` 查看实际名称并修改转发命令 |
| `ModuleNotFoundError: tomllib` | 宿主机 Python 低于 3.11；升级到 3.11+ 或安装 `tomli` |
| 面板上的 P/D 实例为空 | 对照 `kubectl get pods -n mindie-motor` 检查 `config.toml` 的 `prefill_pod` 等名称是否为实际名称 |
