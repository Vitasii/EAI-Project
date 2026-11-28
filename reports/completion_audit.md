# Track 1 完成审计（2026-11-28，北京时间）

本轮直接重读两份官方 PDF，并与代码、保存的动作/视频、真实示范元数据和 ZIP 对照。
未把离线检查算作实机成功，也未重新运行整套 90 回合策略评估。

| 要求 | 本轮核对与证据 | 结论与边界 |
|---|---|---|
| 三个 Gym 环境及场景 | `eai/env.py`、`reports/scene_spec.md`、原始 PDF 的任务与场景；3cm 动态刚体、240Hz 重力/接触、20Hz 目标关节控制、seed/reset/step/timeout | 已实现。桌面中央区域宽度、相机、碰撞模型等简化已披露；不是精确数字孪生 |
| Lift | 最低旋转角点离桌面至少 5cm、先前双指接触、持续接触，保持15步 | 已有20/20专家、30/30独立种子RGB记录；此轮未改其判定 |
| Stack | XY中心差<6mm、真实块间接触、机器人释放、速度阈值、保持15步 | 已有20/20、30/30；此轮未改其判定 |
| Sort 双臂、正确目标与稳定 | 原判定只记每块抓取；本轮新增“两只手均发生过双指抓取”的必要条件，并保留全块边界入区、释放、速度及保持条件 | 修复真实缺口。111条受影响双臂动作流全部真实物理重放，坐标最大差0m、终止时刻和成功/失败均未改变；清除单臂抓取历史的负例被拒绝。详见 `artifacts/audit/dual_grasp_revalidation.json` |
| 采集与RGB策略分离 | 各任务配置中的 `policy_type`、不相交seed；`StateExpert.initialize` 只在专家分支读取真值；RGB仅传images/state/prompt | 专家与RGB未混算 |
| RGB不依赖真值或reset答案 | 原始首帧重算与保存定位结果一致；图像水平移8像素，估计位置按投影相应变化；全黑图像拒绝而非输出记忆答案；访问审计只读3个公开键 | `artifacts/audit/rgb_boundary.json`。固定内参、基座、块尺寸、目标区和开发集抓取补偿属于公开模型先验；没有每回合物体真值输入 |
| reset覆盖与泛化 | Stack分离子区域、Sort颜色分别位于共享区的不同子区域；小yaw、固定光照/相机；初始图像后开环执行 | 仅证明声明分布内表现；不证明颜色位置互换、遮挡、自由相机或实机泛化 |
| 三个真实BC候选 | 与实际250条示范元数据、checkpoint内划分/关节名一致；训练/验证episode不相交；归一化重新计算确认仅使用训练样本 | `artifacts/audit/checkpoint_lineage.json`。新增打包的真实留出480×640多视图帧，不能把它们当新rollout |
| 实机接口 | 新 `DeploymentPolicy` 修复cwd相关模型路径、未生效state_layout、相机别名、明确关节重排/仿射单位转换/绝对限制/host单位限步；两种函数名、6/12维实际推理 | `artifacts/audit/deployment_integration.json`。未知标定未猜测；原adapter作为历史版本保留，现场用新入口 |
| 实机逐次评估入口 | `scripts/onsite_eval.py`、`RecordedCoursePolicy`：任务/试验号、模式、模型/有效配置哈希、RGB/状态/目标、证据拷贝及哈希；完成结果不可覆盖；pending与aborted明确 | 离线测试验证模式分离、限幅、配置变更/证据篡改拒绝。真实模式需要实际现场上下文与标定；软件本身不证明硬件执行 |
| 成功率汇总 | 按模式、任务、checkpoint和有效配置分组；所有完成尝试（含timeout/aborted）计分母，pending另列；Wilson区间 | `artifacts/audit/trial_summary_offline.json` 的离线测试不进入实机分母；实际实机试验仍0 |
| 旧ZIP可移植性 | 在原包外启动旧检查：缺相对config；包内启动：缺未打包real_cache | `artifacts/audit/v1_negative_controls.json`，已复现并修复，不仅是静态推测 |
| 新ZIP可移植性 | 打包原生RGB离线fixture、原评估源码快照、新接口和记录器；清洁Python3.11环境独立安装核心依赖、Bullet及zlib；另用明确的Torch运行时验证模型 | 最终包解包探针见 `artifacts/audit/portable_package.json`；干净核心运行时与共享Torch依赖测试范围分别标明，不宣称已在另一台电脑/4070主机验证 |
| 官方原件 | 六个文件及文件集合与初始SHA-256一致 | `artifacts/doc_integrity.json`；整个doc保持只读。紧凑ZIP不含doc，因此包内审计明确不声称重新核对本地不存在的原件 |

原始实验模块在 `artifacts/evaluated_source/eai/`，旧ZIP保存在
`submission/archive/eai_track1_review_v1.zip`。本轮只收紧Sort判定；RGB控制器、
专家、资产、种子、数据和检查点均未改变。旧统计保留，附上严格重放验证，未增加统计分母。

## 可执行验证

在项目根目录执行（均为后台/离屏，无硬件连接）：

```powershell
.simvenv/Scripts/python.exe scripts/check_offline_deployment.py
.simvenv/Scripts/python.exe scripts/check_rgb_boundary.py
.simvenv/Scripts/python.exe scripts/check_sort_contract.py
# 只在需要重建严格双臂验证证据时执行，约数分钟；不是新策略成功率实验：
.simvenv/Scripts/python.exe scripts/revalidate_dual_grasps.py
```

现场入口、实际配置公式与逐次记录命令见 `reports/onsite_guide.md`。
离线检查现在只依赖包内模型和fixture，不依赖 `data/real_cache`。

## 尚未证明及真正的外部条件

1. 实机成功率：0次实机试验，三个实机分项均未验证。需要实际机器人/课程主机访问、驱动和观测。
2. 实际关节单位/顺序、标定、绝对限位与频率、三台相机的身份和RGB顺序：均需现场核实；模板保留空值/未验证状态。
3. 真实试验的成功条件、干预、失败与视频：需要实际执行及操作员/课程主机记录。当前测试记录均标明offline。
4. 四位团队成员的姓名、学号和真实贡献尚未提供，报告继续保留占位符。

前三个仿真评分项有实现和可复核证据，但不是教师已经授分；文献调研/自定义任务的质量判断仍由教师决定。

最终解包验证已通过：候选ZIP的744个文件逐一匹配清单；在包外cwd以 `-I`
运行，干净、关闭system-site-packages的Python3.11环境从其自身NumPy/SciPy/
OpenCV/Bullet运行三个环境的reset和短物理步进，50处URDF网格引用均在包内。
另用显式指定的已有Torch运行时，从解包目录的原生RGB fixture加载三个模型并
完成记录器集成；干净核心环境还运行了现场CLI汇总。123个运行模块、模型、配置
和资产文件的哈希与被测候选保持一致。最终ZIP仅增补审计记录/文档，打包器再次
核对这些哈希。未把“干净Torch重装”或“异机实测”列为已完成。
