# Running on a Slurm cluster

Slurm is optional. The same Python entry point runs on a workstation. Activate the approved Python/TARA environment before submission, or set `TARA_PYTHON` to an absolute path to its interpreter. Ensure the compute nodes can access the checkout, inputs, output directory and required engine executables. `TARA_NJOY_EXEC` is inherited through the submitted environment if configured; site environment-export policies may differ.

The launcher retains the existing defaults of one node, one task, 45 CPUs and four hours. The old site-specific partition has been removed. Slurm's default partition is used unless configured locally. Check resource limits with your cluster administrator. For example, override the Slurm script defaults through the standard sbatch environment variables:

```bash
export SBATCH_PARTITION=your_partition
export SBATCH_CPUS_PER_TASK=8
export SBATCH_TIMELIMIT=04:00:00
# Optional: export SBATCH_ACCOUNT=your_account
bash cluster_sampling/dispatch_manual.sh
```

The dispatcher checks inputs before submission and writes stdout/stderr to `cluster_sampling/slurm_logs/`. The launcher uses the allocated CPU count for Numba (unless explicitly overridden) and limits unrelated BLAS thread pools. It runs one Python process, sampling selected materials sequentially. Native-engine acceptance is included in the allocated time. Do not run simultaneous jobs that publish into the same output directory. Set site-specific module/environment activation in your local submission environment; it is not part of this shared project.
