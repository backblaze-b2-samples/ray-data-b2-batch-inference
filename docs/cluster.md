# Run on a multi-node Ray cluster

The same `label` command runs on a Ray cluster: Ray Data spreads the clip reads and frame decoding
over every node's CPUs and starts one labeler per GPU. The sample does not provision machines;
start them yourself (any cloud), with the same Python and the sample installed on each.

## 1. Prepare every node

On each machine, install the sample at the same commit, and on GPU machines check the driver
([infra/gpu-vm/README.md](../infra/gpu-vm/README.md)):

```bash
git clone https://github.com/backblaze-b2-samples/ray-data-b2-batch-inference
cd ray-data-b2-batch-inference
make setup
```

Only the node you run `label` from needs `.env`. Ray sends the storage connection, credentials
included, to the other nodes inside its tasks, so keep the cluster's ports on a private network.

## 2. Start Ray

On the head node, start Ray from the sample's environment; it prints the address workers join:

```bash
uv run ray start --head --port=6379
```

On each other node, join it with the head node's private IP:

```bash
uv run ray start --address=<head-private-ip>:6379
```

`uv run ray status` on the head node lists every node and its GPUs.

## 3. Label on the cluster

From the head node, in the sample folder with `.env`, add `--ray-address auto`:

```bash
uv run b2-video-labels label --prefix "$B2_SAMPLE_ROOT" --ray-address auto
```

The throughput report records the node count, the labeler count and each GPU's utilization, so
the one-node and two-node runs of the same clips can be compared. Resume, release and deliver
work as on one machine.

## 4. Stop Ray

On every node:

```bash
uv run ray stop
```
