# 贴图算法与材质

## uv 曲面展开、失真与纹素密度

UV 把三维表面对应到二维纹理。独立烘焙的区域应分开并留边，镜像重复、共用纯色区则可能有意重叠。工坊耳部共用底色，眼球与面部图案需要对齐。应先查实际纹样有无拉伸、翻转或漏色。

一般展开会沿接缝把曲面切成若干岛，分别参数化并打包。最小二乘保角映射（LSCM）尽量减小局部角度失真，但不保证各处面积比例相同。设纹理宽高为 W、H，三角形的归一化 UV 面积绝对值为 Auv，实际表面面积为 A，平均线性纹素密度可估作 √(W×H×Auv/A)。若 A 用平方米，单位为纹素每米。A 接近零时先检查退化几何。相等的密度也可能掩盖一个方向拉长、另一方向压扁，需另看格子长宽与夹角。

工坊静态头像采用定向投影。面部和眼球要对齐同一图案，耳廓顶点则共用底色采样点，不能用独立烘焙图集的规则把这些重叠全部判错。若为外部工具另做独立图集，可先保留眼角、唇缘等连续纹样，把切口放在不抢眼的位置，再用带编号和方向箭头的方格检查翻转、密度和接缝。纯色采样点无法承载独立耳纹，新增细节需另配坐标。

### 来源

- [Lévy 等《Least Squares Conformal Maps for Automatic Texture Atlas Generation》保角展开与图集](https://brunolevy.github.io/papers/LSCM_SIGGRAPH_2002.pdf)
- [Microsoft Learn《Using UVAtlas》分岛、失真与图集间距](https://learn.microsoft.com/en-us/windows/win32/direct3d9/using-uvatlas)

## baking 烘焙、射线误命中与环境遮蔽

烘焙把预计算结果存入贴图或顶点属性。近距离遮蔽会使耳窝、眼窝和颏下变暗，色块深浅不能直接换算为凹陷深度。先核对白模与外缘，区分原画阴影、烘焙遮蔽和当前光照，避免把同一阴影叠加多次。

对法线 n，若用均匀分布的方向 ω 在半球估计遮蔽，可取权重 w = max(0, n·ω)，用 Σ(w×遮挡值)/Σw 估算被挡比例。遮挡值可按距离衰减，无有效样本时不能据此断定全黑。工坊 scripts/head_occlusion.cjs 从 56 个球面方向生成正交深度图，对头颈附近的朝向、深度差和距离加权，再沿网格邻域降噪。结果调制线性顶点色，会随角色一起转动。它不等同于渲染器只衰减间接光的独立遮蔽通道。

外部高模向低模烘焙还需检查投射笼和射线范围。笼面控制投射起点和方向，范围太小会漏掉鼻尖或耳边，过大可能击中邻近部件。若手指表面出现隔壁手指的纹样，先分组匹配源和目标，观察误命中是否消失，再调射线范围。边缘漏色则检查岛外颜色扩展与留白。当前工坊的头颈遮蔽没有这一步高低模转印。

### 来源

- [NVIDIA《GPU Gems》第 17 章，半球可见性与环境遮蔽](https://developer.nvidia.com/gpugems/gpugems/part-iii-materials/chapter-17-ambient-occlusion)
- [Adobe Substance 3D 烘焙通用参数，投射距离、笼与网格匹配](https://experienceleague.adobe.com/en/docs/substance-3d/bakers/bakers-settings/common-parameters)
- [Khronos《glTF 2.0》材质遮蔽与顶点色](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)

## sampling 缩小采样、各向异性与接缝漏色

远景闪烁、斜看糊成一片、缩小后接缝冒出异色，分别可能与高频混叠、斜向过滤和图集留边有关。工坊的静态审核图只取单个纹素，锯齿或断线可能来自采样方式，不能据此认定源图损坏或存在动态闪烁。

双线性过滤在一层纹理中组合相邻四个纹素。多级渐远纹理（mipmap）预先保存逐级缩小的图像，三线性过滤再混合相邻两层的双线性结果。把屏幕坐标 x、y 对应的纹理位置记为 q = (Wu, Hv)，简单的各向同性层级估计为 log₂(max(‖∂q/∂x‖, ‖∂q/∂y‖))，并限制到可用层级。足迹宽约 8 个纹素时约用第 3 层。斜面上足迹可能很长而窄，只按长轴选层会损失短轴细节，各向异性过滤或椭圆加权采样能更好保留方向信息。

工坊静态审核脚本 review_render.cjs 对插值 UV 取整后读取单个纹素，实时查看器则走图形渲染路径。若眉尾在一张小图里断开，先看原图和实时放大结果。外部图集中原层 8 纹素的边缘扩展，到第 3 层只余约 1 纹素，未必覆盖过滤范围。检查实际显示层级与邻岛颜色，扩展本岛边缘并留足岛间距，不能靠加粗眉毛解决采样问题。

### 来源

- [《Physically Based Rendering》第四版，图像纹理、渐远层级与椭圆加权采样](https://pbr-book.org/4ed/Textures_and_Materials/Image_Texture)
- [Khronos《Vulkan》纹理采样、导数与层级计算](https://docs.vulkan.org/spec/latest/chapters/textures.html)
- [Adobe Substance 3D Painter，纹理扩边与接缝](https://experienceleague.adobe.com/en/docs/substance-3d-painter/using/technical-support/workflow-issues/export-issues/texture-dilation-or-padding)

## normals 切线空间、凹凸方向与真实轮廓

法线贴图改变受光方向，不移动顶点。换光后凹凸反转时，检查数据色彩空间、绿色通道方向、镜像切线和三角化。若外轮廓塌陷或衣物穿插，需要复核真实几何。单靠法线贴图无法改变遮挡边界或实际间隙。

glTF 的切线空间法线使用线性数据。把归一化 RGB 记为 c，先解码 m = 2c − 1，将 m 的 x、y 乘以法线强度后归一化。令 N 为单位法线，T 为与 N 正交的单位切线，副切线 B = w(N×T)，其中 w 是切线属性的第四分量，取 +1 或 −1。最终方向为 normalize(Tmₓ + Bmᵧ + Nmᶻ)。镜像 UV 可能改变基底手性。烘焙端与显示端应统一三角划分、顶点法线和切线算法，尤其注意 UV 接缝两侧的切线分裂。

工坊的动作服装使用针织法线。排查时先换成接近 (0.5, 0.5, 1) 的平坦法线，观察裂纹是否消失。若缝只在镜像一边出现，优先看手性。若整块绒纹受光上下颠倒，再核对纹理 Y 轴约定，避免同时翻转图像与绿色通道。若白模侧影仍有缺口，应转查网格。静态头部使用几何法线和颜色贴图，没有对应的脸部法线图可调整。

### 来源

- [Khronos《glTF 2.0》顶点切线、法线纹理与解码规则](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)
- [MikkTSpace 参考实现，切线符号、共享顶点与三角划分](https://github.com/mmikk/MikkTSpace/blob/master/mikktspace.h)
- [《Physically Based Rendering》第四版，法线贴图和凹凸贴图](https://pbr-book.org/4ed/Textures_and_Materials/Material_Interface_and_Implementations)

## pbr 基色、粗糙度与通道约定

glTF 的基色纹理 RGB 按 sRGB 解码，顶点色和粗糙度等数据在线性空间使用。非金属皮肤与织物的反光强弱还受光向、观察角和粗糙度影响。先比较高光范围与底色，避免用提亮肤色补偿过暗的照明。

金属度与粗糙度描述不同性质。微表面模型中，粗糙度越高，微小表面朝向通常分布得越宽，镜面高光随之变宽。电介质保留体内散射带来的颜色，金属的颜色主要体现在镜面反射上。按 glTF 核心约定，基色 RGB 解码到线性后与 baseColorFactor、COLOR_0 逐通道相乘。金属粗糙度纹理的 G 存粗糙度，B 存金属度。遮蔽纹理读取 R，可与前两者共用图像，但须单独绑定。不能把整张数据图按颜色图做伽马变换。

工坊静态导出在 sculta_model.py 中把金属度设为 0，眼球材质粗糙度取 0.32，面部与其他静态材质取 0.76。这是项目表现选择。静态审核图用简化明暗计算，不能据其高光反推精确粗糙度。若查看器和导出结果肤色有偏差，先统一光照、曝光与显示变换，再检查基色解码次数和顶点色乘数。若眼神光始终固定在虹膜图案上，还应区分原稿绘制的亮点与随视角变化的镜面反射。

### 来源

- [Khronos《glTF 2.0》第 3.9 节，金属粗糙度材质及附加纹理](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)
- [Google Filament 材质手册，金属、非金属、颜色与粗糙度](https://google.github.io/filament/main/materials.html)
- [Google Filament 渲染原理，微表面分布与镜面反射](https://google.github.io/filament/Filament.html)

## projection 人像投影、遮挡与接缝配准

正投影在朝向相机的面上保留较多细节，掠视处容易把少量纹素拉长。正面看眼口定位，斜侧追踪眼尾与嘴角，侧面查越界和重影。色图错位而白模正确时，优先检查投影与遮罩，保留原有几何。

正交投影中局部面积缩放与 |n·v| 成正比，n 为单位面法线，v 为单位视线。接近侧向时，原图里很窄的一段可能覆盖很宽的曲面。若扩展为多视角贴图，应先根据相机、深度及面朝向排除遮挡和背面，再按投影分辨率等选择来源，在邻面之间减少无谓切换并协调接缝色差。若两幅画的五官位置已不一致，直接平均会造成双眼线，需先校准或保留单一清晰来源。

工坊从正面头图提取带羽化边缘的五官色层，外围回归基础肤色。recognition.py 用同一套坐标关联眼睑和眼球，并局部修正眼尾、虹膜与嘴角。若眼尾与嘴角同时偏向外，先比对正面图的采样宽度。仅在允许全局返修时，增大 face_uv 通常会缩小映出的横向五官宽度，decal 调整覆盖范围。只有眉尾被截时不宜改动整体眼距。后脑回归底色属于推定，无法从正脸恢复背面的独有图案。

### 来源

- [《Physically Based Rendering》第四版，投影面积与余弦因子](https://pbr-book.org/4ed/Radiometry%2C_Spectra%2C_and_Color/Radiometry)
- [Waechter、Moehrle 与 Goesele《Let There Be Color!》多视角纹理重建](https://mlanthology.org/eccv/2014/waechter2014eccv-let/)
- [作者开源实现 mvs-texturing，视角选择与接缝处理](https://github.com/nmoehrle/mvs-texturing)

## skin 肤色、原画阴影与次表面散射

肤色图案、受光明暗和镜面高光应分别判断。单幅画无法唯一恢复固有色。按当前阶段保留指定的肤色、唇色与标志性色斑，检查大块阴影是否在新光照下重复变暗。皮肤的柔和过渡不能简单靠模糊五官获得。

简化的线性漫反射模型可写为图像 I ≈ 反射率 R × 明暗 S。增加 R 并按比例降低 S 就可能得到相同的 I。绘制高光、投影和风格化分阶会进一步增加不确定性。次表面散射还允许光从一个位置进入、在内部传播后从另一位置出射，影响范围受材料和物体尺度影响。给整张脸统一提红或柔焦，无法重现局部厚度与入射方向造成的变化。

工坊对正面图以取样肤色为底，依据色差和眼唇区域遮罩保留颜料细节，减弱大范围明暗。身体多用顶点色，耳部结合局部遮蔽做暖色修饰。这是美术近似，当前静态材质没有求解次表面光传输。若鼻侧在材质图里出现两条边界，先看白模是否只有一次转折，再比较原稿阴影与当前光向。若原稿明确保留赛璐璐分界，须按指定风格解释。浅色痣、淡妆或低对比腮红也可能随阴影一起被弱化，需回看定稿。

### 来源

- [Janner 等《Self-Supervised Intrinsic Image Decomposition》单图分解的多解性](https://people.csail.mit.edu/janner/papers/intrinsic_nips_2017.pdf)
- [Jensen 等《A Practical Model for Subsurface Light Transport》次表面光传输与扩散](https://graphics.stanford.edu/papers/bssrdf/)

## knit 程序针织纹理与动作稳定性

织纹按静止表面的坐标生成，随服装变形。跟踪同一针脚与裤口、接缝的相对位置，区分布料拉伸、纹样滑移和远景混叠。颜色对比、法线强度与粗糙度要分别核对，贴图统计量无法证明衣料没有穿插。

平面高度场 h 的微小起伏可近似为 normalize(−∂h/∂x, −∂h/∂y, 1)。用左右、上下邻点做中心差分时，若要得到物理坡度，应除以两倍采样间距并统一高度单位。周期纹理的边界应跨到另一侧取样，避免每次重复都产生一道亮缝。工坊 scripts/knit.mjs 组合周期波生成 256×256 样片，以约 48 毫米为重复尺度，按静止网格的横截角度与高度铺设。法线差分采用美术强度系数，不能据此反推真实纱线直径。

工坊查看器和单帧导出共用针织样片。检查色纹标准差、法线横向分量的均方根和粗糙度后，再对比站姿、屈膝与回正帧。若针脚间距随裤面拉长且回正后复原，可能是正常形变。若图案相对同一片布的边界持续漂移，先查是否误用逐帧世界坐标。若漂移仅在远景出现，放大并慢放核对混叠。衣物外缘的鼓包和离身距离应使用几何证据，调节纹理强度无法修复这些问题。

### 来源

- [Blender 手册，未变形坐标与随形纹理](https://docs.blender.org/manual/en/3.0/render/shader_nodes/input/texture_coordinate.html)
- [《Physically Based Rendering》第三版，高度场偏导与凹凸映射](https://www.pbr-book.org/3ed-2018/Materials/Bump_Mapping)
- [《Physically Based Rendering》第四版，图像纹理的过滤与重复边界](https://pbr-book.org/4ed/Textures_and_Materials/Image_Texture)

## visibility 可见面、法线和审图证据

逐视角区分轮廓、几何凹陷和明暗变化。记录发力、保持、回落时可见的变化，换光后复核，单独指出邻区与本区证据。

光栅化时前景三角面决定该像素由谁覆盖。移动边界可能暴露原来被遮挡的面。共享顶点的法线也会因相邻三角面变化而改变。

工坊逐像素核对前后可见修复面的并集，同时保留全图独立审核与对照审核。几何量、投影响应、风格化可读性分别判断，不能互相抵销否决。

工坊静态拟合先核验正面唇峰和口角，再分别在斜侧、正侧提取颏下受光边界。深描线、背景和断开的单点不能充当阴影。颏下色阶只参与材质着色，焊接后的双唇另在白模校验体积与折角。耳甲区增加可见面采样密度并对照实际纹素过滤结果，保持外轮和耳垂连接。逐视角复测既有最佳误差，任何局部改善都不能抵消其他独立否决。

### 来源

- [Gomes 等 · Creating and Reenacting Controllable 3D Humans With Differentiable Rendering](https://openaccess.thecvf.com/content/WACV2022/papers/Gomes_Creating_and_Reenacting_Controllable_3D_Humans_With_Differentiable_Rendering_WACV_2022_paper.pdf)
- [Sorkine 与 Alexa · As-Rigid-As-Possible Surface Modeling](https://igl.ethz.ch/projects/ARAP/)
