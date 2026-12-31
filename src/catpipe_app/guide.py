"""Built-in Chinese menu reference. Reading it requires no project or GPU."""
from .project import PRESETS

TOPICS = (
    ("项目、表面与模型", "reactions output structure model", """01 新建，02 打开已有 TOML，03 更换表面或模型。
[surface] structure 可用 VASP、ARC 或带晶胞和周期信息的扩展 XYZ。
[calculator] backend 默认 auto，按 .pth (HPNN) 或 .tmace (TurboMACE) 选择。模型须覆盖所有元素。
TurboMACE 支持单点、弛豫、吸附准备、筛选、频率和 CUDA 过渡态搜索。新项目默认关闭 D3，可按训练参考开启。
[project] reactions 指向分组 JSON，output 指定结果目录，默认 run。
TOML 中相对路径以配置文件所在目录为准。菜单选文件时可输入绝对路径。
选择表面文件或输入 @example 使用 bcc Fe(100) 2×2。可用 @later 延后提供模型。"""),
    ("吸附区域与碳空位", "is_region carbon_vacancy", """04 → [surface]
is_region = "auto"   利用表面重复周期减少等价吸附位点。
is_region = "full"   在整个表面采样，适合检查位点覆盖，计算量可能增加。
参与扩散的物种会使用全表面采样。
carbon_vacancy = true   同时准备单个表面碳空位结构。无表面碳时跳过。
后续默认在弛豫后的完整表面上生成吸附结构。"""),
    ("固定原子", "fixed_indices fixbelow fix_bottom_fraction", """04 → [surface]
fix_bottom_fraction = 0.30   按 z 从低到高固定底部约 30% 的表面原子。
输入 0.30，不要输入 30。范围为 0 ≤ x < 1，按原子数计算。
设为 0 关闭比例固定，输入结构自带的 FixAtoms 仍保留。
手写 TOML 可用 fixbelow 作为别名，两者只写一个。
22 → 04 可用 fixed_indices = [0, 2, 5] 指定输入表面上的原子编号，从 0 开始。
指定编号会取代按高度固定设置。与 fix_bottom_fraction 二选一，结构自带的 FixAtoms 仍生效。"""),
    ("弛豫阈值与步数", "fmax max_steps batch_is batch_fs overlap_pairing", """04 → [optimization]
fmax = 0.05   最大力收敛阈值，单位 eV/Å，须大于 0。
max_steps = 500   单次结构弛豫步数上限，须为正整数。
22 → 02 可设置 batch_is（跨物种初态合批）及 batch_fs（跨解离反应末态合批）。
两个选项默认关闭，parallel_reactions 大于 1 时生效。合批可能改变弛豫落点。
overlap_pairing 默认为 true。并行反应数大于 1 且关闭 batch_fs 时，可让 CPU 配对与下一条解离反应的 GPU 弛豫同时进行。额外使用一个 CPU 子进程。
阈值越小通常越费时。达到步数上限时仍需检查收敛状态。
这些参数用于结构弛豫，NEB、Dimer 另有收敛设置。"""),
    ("显卡、批量与色散", "device batch_size dispersion backend d3_backend d3_damping", """04 → [calculator]
device = "cuda:0"   使用第一张可见 GPU，编号受 CUDA_VISIBLE_DEVICES 影响。
batch_size = 8   每批结构数。可填正整数或 auto，手写 TOML 用 "auto"。
22 → 09 可为兼容的 .pth 选择 hpnn2（CUDA FP32 样条插值）。auto 仍使用 hpnn。切换后端请使用新输出目录。
HPNN 的 auto 在启动时估算 1–8。TurboMACE 的 auto 由弛豫器按可用显存调度。
d3_backend = "auto" 默认在 CUDA 使用 CC-D3。内置推理版只提供 CC-D3，需设置 CATPIPE_D3_TABLE。
d3_damping = "zero" 或 "bj"，默认使用 PBE 零阻尼。
dispersion = "d3" 或 "none"。请按势函数训练方式选择，避免重复计入色散。"""),
    ("TS 搜索额度与目标", "max_pairs min_pairs verified_target good_target", """05 → [search]
max_pairs = 300   每条反应最多尝试 300 个初态–终态配对。
verified_target = 5   目标为 5 个指纹不同的 Verified 组。
也可选 good_target，二者只能选一个。重复命中同一指纹组只计一次。
min_pairs 为最少尝试数，须为正整数且不超过 max_pairs。
满足最少尝试数及目标、用完预算或队列耗尽均可结束搜索。
07 可查看单反应覆盖全局参数后的实际预算。"""),
    ("反应能筛选", "energy_cutoff energy_filter", """05 设置阈值，筛选方式可在 TOML 的 [search] 中修改。
energy_cutoff = 2.0   单位 eV，允许 0 或正数。
energy_filter = "absolute"   当 |ΔE| 大于阈值时跳过 TS 搜索。
"endothermic" 仅跳过 ΔE 大于阈值的吸热反应，"off" 关闭筛选。
例如 ΔE = −3 eV 时，阈值 2 eV 的 absolute 会跳过，endothermic 会保留。
这里的 ΔE 是反应能，与活化能不同。扩散任务不使用此筛选。"""),
    ("频率、双下坡与 TS 等级", "frequency_scope downhill mass_weighted_screen", """05 → [verification]
frequency_scope = "local"   解离及转移检查吸附物，扩散加入邻近表面原子。
"full" 追加全部可动原子复核，计算量通常更大。
Good 通过过渡态筛选。Verified 还需双下坡端点符合目标反应。
Strict Verified 还要求全活动区频率及相应验证证据。三个等级不能相加。
downhill 控制双下坡，mass_weighted_screen 控制质量加权辅助筛选。
若手动关闭双下坡，请使用 good_target 并关闭质量加权辅助。"""),
    ("预设与并行调度", "preset strategy slots window parallel_reactions", """01 选择内置模板后可选预设。每行依次为配对上限、Verified 目标和频率范围。
""" + "\n".join(f"{name:10} {v['pairs']:4} 对   {v['target']} 组   {v['scope']}"
                for name, v in PRESETS.items()) + """
自选 JSON 保留原配置。手写 [search] 可用 strategy 选择搜索策略。
首次试跑建议使用 adaptive。parallel_reactions 为同一表面同时搜索的反应数（1–128）。
默认 1 使用反应内 slots 槽位和 window 调度窗口。大于 1 时每条反应每轮搜索一个配对，
达到各自目标或上限即退出。TS 阶段共享 GPU，初末态生成仍按反应进行。
两者均为正整数，与每批结构数 batch_size 和配对上限 max_pairs 分开设置。"""),
    ("构型采样与去重", "max_is max_fs_num max_structures en_window d_dif e_dif fs_dedup fs_ene_diff ads_rmsd ads_max slab_rmsd", """22 → 05 [sampling] 与 06 [fs_options]
max_is 为生成解离产物选取的初态上限，en_window 是能窗（eV）。max_fs_num 为末态数上限，0 不限。
max_structures 限制转移候选数。d_dif 和 e_dif 为结构去重的距离（Å）及能差（eV）。
fs_dedup 选择 rmsd 或 fingerprint。fs_ene_diff 为能差，ads_rmsd、ads_max、slab_rmsd 为吸附物均方根位移、最大位移及表面均方根位移阈值（Å）。"""),
    ("路径与输出", "n_images max_images neb_steps climb_after neb_fmax handoff_fmax dimer_steps dimer_fmax delta save_all save_pairs", """22 → 07 [ts_options] 与 08 [output]
n_images 是内部图像数，max_images 是上限。neb_steps 和 dimer_steps 为步数上限，climb_after 为开始爬山的步数。
neb_fmax、handoff_fmax、dimer_fmax 为收敛和转交阈值（eV/Å）。delta 为有限差分位移（Å）。
save_all 保存全部优化构型，save_pairs 保存配对结构。单反应覆盖值优先。留空继承配置。"""),
    ("多表面任务", "surfaces", """29 或 GUI 多表面。公共 TOML 提供模型、D3 和反应。清单逐面替换结构和固定规则。
默认按各面基底 z 从低到高取 30%，同层截断会标记。输入自带的固定原子始终保留。
纯吸附可填写 CO H O，不计算 TS。续算允许增补，改变准备条件请另建输出目录。"""),
    ("独立计算", "toolbox", """28 或 GUI 计算工具箱运行单项命令。各命令可查 --help。工具箱只从项目初始化模型、设备和 D3。
可选参数按命令行格式填写，如 --steps 200 --fmax 0.05。独立计算必须使用新输出路径。"""),
    ("导入吸附物", "ads ads_graph", """26 或图形工作台的吸附物库可导入 VASP、ARC 和 extxyz。
填写名称、帧号、元素组成，例如 C 1 O 1 H 1。按结构中的原子编号核对连通片段。
最低 z 原子作为原点。追加构型保留主构型，反应中继续使用物种原名。
历史任务可用 CATPIPE_LIBRARY_REVISION=builtin 或先前版本目录指定只读库。"""),
    ("HPNN2 与 TurboMACE GPU 预计算", "surface_batch is_batch fs_batch endpoint_batch neb_batch dimer_slots freq_batch full_freq_batch downhill_batch", """30 对当前项目做短步实测，另存推荐配置和 JSON 计时报告。打开新 TOML 再运行。
[performance] surface_batch 控制表面与缺陷弛豫，is_batch 和 fs_batch 为初态和解离末态弛豫上限，endpoint_batch 和 downhill_batch 控制端点和下坡。
neb_batch 按内部图像分块，dimer_slots 为同时活跃的 Dimer 数。freq_batch 和 full_freq_batch 控制局部与全自由原子频率位移批大小。
推荐值仅针对当前模型、显卡和样本。更换模型或表面后建议重测。"""),
)

LESSONS = (
    ("认识计算流程", """第一次试用可输入 catpipe wizard 或在主菜单选 01，默认继续向导。默认模板为 131，首次快速试跑可选 1（CO）。
选模板 → 选文件 → 表面与弛豫 → 搜索目标 → 增补反应 → 核对、保存并检查
16 可从当前项目继续设置。后续页中的编号是手动模式的主菜单入口。
程序先弛豫表面，再生成、优化和识别吸附结构，筛选反应能。
之后生成并配对初态 IS 与终态 FS，用 NEB 寻找路径峰值，再用 Dimer 精修。
最后检查虚频和双下坡结果，归档各等级的最低能过渡态 TS。"""),
    ("选择输入", """01 → 1 选 CO 解离，选 fast 做小预算试跑。
选择自己的表面结构文件，按序号或路径选择可信的 Fe/C/O 模型。
没有模型可填 @later，完成输入检查后再用 03 设置模型。
已有项目选 02 加载自己的 TOML，也可运行 catpipe menu -c my.toml。
打开或预览配置不会启动计算。"""),
    ("设置计算与搜索", """04 设置吸附区域、固定比例、碳空位、弛豫、D3、批量和 GPU。
示例可选 auto、0.30。按回车保留提示框里的值，输入 ? 查看当前参数。
05 示例依次填 300、verified、5、2.0、local。
表示每反应最多尝试 300 对，目标 5 个不同的 Verified，反应能阈值 2 eV。
首次试跑可直接沿用 fast 的小预算。07 检查每条反应的最终设置。"""),
    ("编辑与增补反应", """06 每行输入一个任务，空行结束。此处 ? 显示物种表，json 批量导入。
27 或在 06 输入 lib 打开反应库。可从吸附物键图重新生成，或读取已保存的 JSON。
f CO 精确筛选，all 全选筛选结果，- 1,3-5 移除，save 保存整库，export 保存已选，ok 更新草稿。
CO = C + O             解离
CO + CO = CO2 + C      氧转移
diff CO                扩散
ads OH                 仅添加吸附物
08 另存完整项目。若原网络已算完，02 打开 → 06 增补 → 09 仅保存新增任务。
09 会独立准备所需物种，不会覆盖旧数据库。保存后菜单切换到新项目。"""),
    ("检查、启动与续算", """08 或 09 指定新目录，生成 catpipe.toml 和 reactions.json。
10 检查输入，17 诊断环境，18 执行 GPU 单点检查，11 启动完整网络。
19 可只准备表面和物种，或执行到反应筛选。22 提供筛选、并行和验证设置。
运行时可在另一终端执行 catpipe status -c 项目目录/catpipe.toml。
中断后用 02 打开原配置，选 12 续算。保留原模型、计划和检查点。
程序复用已完成反应，从未完成反应的起点重做。13 查看进度。"""),
    ("读取结果", """默认输出目录为项目下的 run。自定义目录以 [project] output 为准。
pipeline.log 记录运行过程，summary.json 汇总各反应状态。
results/best_verified_ts.csv 列出每条已验证反应的最低能 TS。
results/all_best_verified_ts.arc 保存对应结构，catpipe.db 用于查询归档。
filtered 表示反应能筛除，blocked 表示缺少必要反应物或物种。
20 可查询、导出或合并结果。21 预览未验证反应并生成补算项目。
补算项目用 02 打开，再选 12 续算。06 用于添加新反应。
23 拆分多卡任务，24 对 run 或分片根目录做 OneClick 分析。
25 输入进料和目标产物，例如 CO+4H 和 CH4，复用分析目录搜索 PES。"""),
)


def page(title, body):
    print(f"\n  ── {title} ──")
    for line in body.splitlines():
        print("  " + line)


def help_menu(field=None):
    if field:
        for title, keys, body in TOPICS:
            if field in keys.split():
                page(title, body)
                return
    while True:
        print("\n  Help  参数说明")
        for i, (title, _, _) in enumerate(TOPICS, 1):
            print(f"  {i:02}  {title}")
        key = input("  编号或参数名，00 返回 > ").strip().lower()
        if key in ("0", "00", ":q", ""):
            return
        for i, (title, keys, body) in enumerate(TOPICS, 1):
            if key in (str(i), f"{i:02}") or key.split(".")[-1] in keys.split():
                page(title, body)
                break
        else:
            print("  未找到该参数，请重新选择。")


def instruction():
    i = 0
    while True:
        title, body = LESSONS[i]
        page(f"Instruction  {i+1}/{len(LESSONS)}  {title}", body)
        action = "下一页" if i+1 < len(LESSONS) else "结束"
        key = input(f"  回车{action}，p 上一页，输入页码跳转，00 返回 > ").strip().lower()
        if key in ("0", "00", ":q"):
            return
        if not key:
            i += 1
            if i == len(LESSONS):
                return
        elif key == "p":
            i = max(0, i-1)
        elif key in {str(n) for n in range(1,len(LESSONS)+1)}:
            i = int(key)-1
        else:
            print(f"  请输入 1 到 {len(LESSONS)} 之间的页码。")
