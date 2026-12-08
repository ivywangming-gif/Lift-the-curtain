恢复入口保留全部已完成ID、预算账本和原始数据。已有服务存活时不再次启动。

```bash
systemctl --user status sim5090-r2m-quality-pipeline-v2.service --no-pager
journalctl --user -u sim5090-r2m-quality-pipeline-v2.service -n 40 --no-pager
cd /home/ivy/curtein/round4070-g-5090
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_r2m_quality.py
```

服务确已退出且不存在活动worker时，从同一可恢复入口启动：

```bash
systemd-run --user --unit=sim5090-r2m-quality-pipeline-v2 --collect --working-directory=/home/ivy/curtein/round4070-g-5090 --property=Type=exec /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/run_sim5090_r2m_quality_pipeline.py
```

不要重置ORDINARY_SKILLS_CHECKPOINT、budget_ledger、已冻结cohort或checkpoint。技术熔断时先读取PIPELINE_FAILURE.json和branches，修复具体原因后登记真实修订，不能无修改重跑失败ID。
