# 雕塑学与数字塑形

## mass 圆雕的体量、负空间与重心

圆雕从不同方向占据空间。正面限定宽高，侧面补充前后厚度，斜面揭示体块如何相接。先比较大形与空隙，再看小起伏。轮廓吻合仍可能藏着深度误差，未被原稿记录的背面只能作为推定。

传统雕刻从整块材料中去除余量，泥塑可逐次添加体积，再削回多余部分。两者都能借助外包轮廓和负空间校形。以人体为例，臂与躯干之间的空隙随视角改变，有时被前臂遮住。只看正面时，很难区分上臂过粗、肩带前移和手臂转向。三维重建中，即使物体不动且相机标定准确，多个轮廓逆投影的交集也只能限定外包范围，完全藏在各轮廓内的凹陷仍可有多种深度。

工坊先把头顶、足底与身体中线对齐，依次核对颅块、胸廓和骨盆的宽厚与倾斜，再看肘腰、指缝和腿间的负形。若正面合适而斜面腰侧变窄，先检查手臂遮挡和姿势差异。正侧图为展示躯干而后展手臂时，不能直接拿三幅剪影求同一姿势的交集。静态双足站立可检查承重方向，单凭实色面积无法确定物理质心。背面应延续侧面的厚度与转折，说明推定范围。

### 来源

- [盖蒂博物馆《Working with Sculpture》雕塑与观看空间](https://www.getty.edu/education/for_teachers/curricula/sculpture/background1.html)
- [盖蒂博物馆《Working with Sculpture》雕、塑、铸与组装](https://www.getty.edu/education/for_teachers/curricula/sculpture/background2.html)
- [盖蒂博物馆《Understanding Formal Analysis》形体与负空间](https://www.getty.edu/education/teachers/building_lessons/formal_analysis.html)
- [卡内基梅隆大学《Coplanar Shadowgrams》多轮廓重建与标定误差](https://www.cs.cmu.edu/~ILIM/projects/IM/coplanar/)

## planes 大面朝向、转折宽度与侧光

相邻面朝向改变得越快，侧光下的明暗过渡往往越窄。沿同一解剖位置追踪亮面、过渡面和背光面，并与斜侧剪影交叉核对。单条暗带可能来自投影、法线或色纹，不能直接认作几何折痕。

在均匀哑光表面、单方向照明且无遮挡的简化条件下，直接漫反射亮度正比于 max(0, n·l)，n 为单位法线，l 为指向光源的单位向量。相同亮度可以对应多种朝向，掠射光会放大小幅法线差异。数字雕塑中削平高点、填补低点、向平均面靠拢的结果不同。想保留颧面朝向又减弱突兀凹槽，局部回填通常比反复抹平整个面颊更有针对性。

工坊用无贴图侧光图顺着眶下缘、颧体到颊部观察。若色图有深沟而白模连续，先查色块和遮挡。若白模也有横带，再看相邻斜面、外缘与剖线。mesh_audit.py 的 band_bend 沿多条纵线比较前后两段斜率角，取各高度跨线中位数的峰值。它对宽横折敏感，局部小凹坑可能被中位数消去。材质图与侧光图的光向不同，比较时要追踪同一结构，不能直接把两图亮度相减。

### 来源

- [《Physically Based Rendering》第四版，辐照度与朗伯余弦定律](https://pbr-book.org/4ed/Radiometry%2C_Spectra%2C_and_Color/Radiometry)
- [盖蒂博物馆《Exploring Value to Create Form》亮度层次与投影](https://www.getty.edu/education/teachers/classroom_resources/tips_tools/downloads/exploring_value.pdf)
- [Blender 5.2 雕刻手册，削平、填充与平滑笔刷](https://docs.blender.org/manual/en/5.2/sculpt_paint/sculpting/brushes/brushes.html)

## relief 浮雕的深度压缩与五官起伏

浅浮雕用少量起伏、边缘遮挡和转折宽度表达层次。在可旋转头像上，睑缘、鼻尖和唇峰还要经得起侧视。先保留支撑面与投影，再调局部凹凸，避免把原画每条暗线都刻成等深的槽。

浮雕依托背景面。高浮雕可随局部轮廓大幅离开底面，浅浮雕可在很薄的层次里组织遮挡。多纳泰罗的扁平浮雕借助透视安排前后关系，说明画面读起来有深度，实际厚度却可以很小。把这种方法用于圆雕时，适合借鉴的是主次起伏的组织。特定视点下成立的空间压缩，一旦绕到侧面便可能暴露体积不足。

工坊观察口周时，先在侧面找到上唇、下唇、唇下沟、颏前点的前后顺序，再在斜面看口角向颊面收束。原稿若只用很短的色线提示闭口，白模仍可通过上下两块软体积相接表达。嘴缝太硬时，区分整体前突、唇垫厚度与缝隙深度。对应控制为 lips、lip_pad、lip_cleft，仅在当前节点允许时选取。修后同时检查侧面投影和正面闭口神态。耳轮同理，先看卷边对内层的遮挡，再决定耳甲凹面是否过浅，保留原定简化程度。

### 来源

- [盖蒂博物馆《Relief》浮雕底面与高低起伏](https://www.getty.edu/news/relief-sculpture-definition-art-term-venus-type/)
- [大都会艺术博物馆 James David Draper《Donatello》扁平浮雕与透视](https://www.metmuseum.org/essays/donatello-ca-1386-1466)
- [维多利亚与艾尔伯特博物馆《Donatello – a master at work》浅浮雕的制作与空间感](https://www.vam.ac.uk/articles/donatello-a-master-at-work)

## topology 分件搭接、流形与局部重构

闭合曲面的每条边应由两面反向共用，顶点邻域还须连成一圈。拓扑正确仍可发生几何自交，分件搭接也可能具有合理接触。分别核对断口、穿插和表面明暗，再决定是否需要处理连接处。

把若干三角面沿边绕顶点走一周，若出现互不相连的两圈，便可能是两个壳只共用一个顶点。另一个常见陷阱是不同三角形的内部在空间相穿，而索引仍然完整。检查时要分开看面朝向、零面积或狭长三角形、边界、连通分量以及空间相交。若渲染网格在 UV 缝或硬法线处复制了顶点，还需结合几何位置和预期连接关系解释索引边界，不能见缝就焊。

工坊在 mesh_repair.py 中对躯干和双臂、两侧短裤片分别做布尔并集，要求各融合结果为单个无柄闭合曲面。这个约束只适用于所选部件。融合带内尝试改换相邻三角形的公共对角线，同时检查新面方向。眼球与眼睑等则保留分件。审核肩头亮缝时，对照背面和腋下是否有实际透空，再看接触与自交结果。仅有平滑明暗无法证明连接已修好，也不应把搭接式模型直接视为可打印的单一实体。

### 来源

- [CGAL《Polygon Mesh Processing》曲面定义与交叉检测](https://doc.cgal.org/latest/Polygon_mesh_processing/index.html)
- [CGAL《Polygon Mesh Repair》非流形顶点、退化面与方向修复](https://doc.cgal.org/latest/PMP_Mesh_repair/index.html)
- [Open3D 网格教程，边和顶点的流形条件、自交及水密性图例](https://www.open3d.org/docs/latest/tutorial/geometry/mesh.html)
- [Manifold 官方文档，实体布尔运算与输入条件](https://manifoldcad.org/docs/html/)

## repair 受限修形、收缩与复核

邻点平均能削弱局部噪声，也会收缩凸面、磨掉骨点。返修前标明待改区域、必须保留的轮廓与验证视角。用最小可解释的改动处理主因，再从同机位查看交界处、相邻体块和衣物余量。

一种显式拉普拉斯平滑写作 p′ = p + λw(邻点平均位置 − p)。在同一轮用旧顶点计算全部新位置，λ 控制单步幅度，w 控制局部影响。平面上分布不均的点也可能沿表面移动，凸面更可能向内退。调小步长只能缓和单步位移，多次迭代依然会损失体量。体积补偿、带约束的隐式平滑属于其他方法，不应假定任何平滑都自动保体积。

工坊融合修形采用 λ = 0.5，从交界边按网格邻接扩展并衰减权重，另保护裤腰与裤口。网格步数并非毫米，同一范围参数在不同面密度下影响宽度不同。肩臂交界有硬脊时，先比对正背面斜率和腋下空隙。若扩大 shoulder 后硬脊变弱却削平肩峰或让上衣穿出，应缩回影响范围并复查覆盖。短裤中缝同样要区分上部融合痕与下部正常分叉。记录复核证据及仍存在的限制，不能把参数变化本身当作通过依据。

连降复盘时，分别记录目标位置、边界邻域、实际变化和预期变化。先排查相同输入评分冲突，再区分白模体积、材质投射和解剖依据。可借鉴信赖域方法的局部步长控制，预测失效时收缩改动范围。工坊仅采用有界单参数试验，不执行完整非线性优化。局部曲面编辑可用相对邻域的拉普拉斯坐标描述几何细节，并约束交界外圈。材料残影须追到纹理坐标和接缝，不能靠加大平滑半径消除。

### 来源

- [Ceres Solver · Trust Region Methods，局部步长与实际改进](https://ceres-solver.readthedocs.io/latest/nnls_solving.html)
- [Sorkine 等 · Laplacian Surface Editing，局部约束和细节保持](https://igl.ethz.ch/projects/Laplacian-mesh-processing/Laplacian-mesh-editing/)
- [Desbrun 等《Implicit Fairing of Irregular Meshes》离散扩散、收缩与体积补偿](https://graphics.stanford.edu/courses/cs164-10-spring/Handouts/ImplicitFairing.pdf)
- [Taubin《A Signal Processing Approach to Fair Surface Design》网格滤波与约束](https://graphics.stanford.edu/courses/cs164-10-spring/Handouts/taubin.pdf)
- [Blender 5.2 雕刻手册，平滑笔刷的体积影响](https://docs.blender.org/manual/en/5.2/sculpt_paint/sculpting/brushes/brushes.html)

## binding 蒙皮权重与关节过渡

绑定要按骨骼编号插值，核对非负、归一及邻环突变。比较线性蒙皮与刚性混合的结果，再定位关节塌缩来源。

有界双调和权重通过约束拉普拉斯能量获得控制场。双四元数混合需要统一符号再归一。两者分别针对权重分布与变换插值，不能互相替代。

工坊在静止网格检查有效骨骼、权重丢失和过渡范围。在相同骨轨道下测量线性混合矩阵的体积缩放及刚性混合对照差。对照差大不能单独证明蒙皮是唯一成因。

### 来源

- [Jacobson 等 · Bounded Biharmonic Weights for Real-Time Deformation](https://igl.ethz.ch/projects/bbw/bounded-biharmonic-weights-siggraph-2011-compressed-jacobson-et-al.pdf)
- [Kavan 等 · Skinning with Dual Quaternions](https://users.cs.utah.edu/~ladislav/dq/index.html)

## locality 环线、局部刚性与约束边界

按网格连通关系追踪纵向和横向邻居。保留边界三角面，沿材料方向分配矫正，检查折角是否移到了旁边。

局部刚性方法鼓励邻域在变形中接近刚体运动。对可压缩表面应允许有方向的应变。仅靠无方向平均会损失腱缘起伏，并可能跨过相互接近的皮肤。

工坊使用按边长和方向加权的邻域正则化，限制校正位移沿纵向的突变。它没有执行完整的局部旋转估计。约束应在量化后再次核验。

### 来源

- [Sorkine 与 Alexa · As-Rigid-As-Possible Surface Modeling](https://igl.ethz.ch/projects/ARAP/)
- [Jacobson 等 · Bounded Biharmonic Weights for Real-Time Deformation](https://igl.ethz.ch/projects/bbw/bounded-biharmonic-weights-siggraph-2011-compressed-jacobson-et-al.pdf)

## feedback 姿态矫正与修复归因

区分原始蒙皮、局部塑形和最终渲染。先看哪一步引入异常，再确认修正不会在其他视角制造尖折。

几何形变可以从控制点和渲染误差获得约束。单个投影不能确定被遮挡的深度，光照和法线还会影响像素变化。

工坊在同一姿态记录分工序增量，按真实网格可见三角面回查。局部敏感性仅说明该步值得排查。缺少同向的审图与实测证据时停止，禁止把分数当作拟合目标。

### 来源

- [Sorkine 与 Alexa · As-Rigid-As-Possible Surface Modeling](https://igl.ethz.ch/projects/ARAP/)
- [Gomes 等 · Creating and Reenacting Controllable 3D Humans With Differentiable Rendering](https://openaccess.thecvf.com/content/WACV2022/papers/Gomes_Creating_and_Reenacting_Controllable_3D_Humans_With_Differentiable_Rendering_WACV_2022_paper.pdf)
