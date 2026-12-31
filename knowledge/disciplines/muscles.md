# 肌肉学

## action 肌肉的作用线、力臂与收缩方式

肌肉通过附着点传递拉力，绕关节的作用取决于力的方向和力臂。主动缩短为向心收缩，受力时主动控制伸长为离心收缩，整体长度近似不变仍可产生等长张力。静态轮廓不足以推断激活度或肌力数值。

在单轴近似下，一条肌肉对该轴的力矩等于肌力乘以带符号的有效力臂。比如拉力为 100 牛、力臂为 0.03 米，贡献的力矩大小为 3 牛米。力臂随关节角度和肌腱绕行路径变化。主动肌、协同肌和拮抗肌可同时出力，多组肌力分配能产生相同净力矩。屈肘举物时屈肘肌可主动缩短，停住时仍维持张力，缓慢放下时则可在伸长中制动。

工坊看动作时，先记录负重方向、哪一端固定、关节角度如何变化，再解释肌腹和肌腱的形态。读取本项目模型结果时，区分力矩、肌力与激活度。当前 biomechanics.py 的 recruit 在给定膝力矩下用刚性肌腱近似和优化分配肌力，残差描述力矩是否配平。残差很小仍不能证明这组激活是唯一解，也不能据此按比例放大肌肉轮廓。

### 来源

- [OpenStax《Anatomy & Physiology》向心、离心和等长收缩](https://pressbooks-dev.oer.hawaii.edu/anatomyandphysiology/chapter/nervous-system-control-of-muscle-tension/)
- [OpenStax《Anatomy & Physiology》肌群协作、肌束与杠杆](https://pressbooks-dev.oer.hawaii.edu/anatomyandphysiology/chapter/interactions-of-skeletal-muscles-their-fascicle-arrangement-and-their-lever-systems/)
- [《Neuromusculoskeletal Modeling》从肌力和力臂估计关节力矩](https://pmc.ncbi.nlm.nih.gov/articles/PMC1357215/)
- [《Is My Model Good Enough?》肌骨模型验证、误差与适用范围](https://pmc.ncbi.nlm.nih.gov/articles/PMC4321112/)

## face 眉眼、口角与咀嚼肌的牵引方向

额肌提眉，皱眉肌牵眉向内下方。眼轮匝肌参与闭眼，提上睑肌抬起上眼睑。颧大肌牵口角向外上方，降口角肌向下牵拉口角，口轮匝肌可闭唇或使唇前突。咬肌和颞肌参与上提下颌。

许多表情肌的纤维止于皮肤或与邻近肌纤维交织。口角附近的肌性汇合点同时接受多方向牵拉，嘴角、唇缘和颊部的变化可彼此关联。眼轮匝肌的睑部参与轻闭眼，眶部参与用力闭眼。抬眉涉及额部皮肤，抬上睑改变睑缘对虹膜的遮挡，两种动作可以分别观察。咀嚼肌主要改变下颌运动和耳前、颞部的张力。

工坊以同一角色的中性图为基准，分别比较内外眉端、睑裂高度、口角相对唇中央的位置和颏点。若要呈现轻微笑意，先在斜侧看口角外上移时颊部如何承接，再在侧面核对唇前突与下颌位置。不要通过抬高整个下巴来替代口角变化。若只有睫毛变粗、睑缘位置不变，记录为线条变化。单张图只能描述当下可见形态，无法证实一段短暂动作或人物内心状态。

### 来源

- [OpenStax《Anatomy & Physiology》表情肌、咀嚼肌与头颈肌](https://pressbooks-dev.oer.hawaii.edu/anatomyandphysiology/chapter/axial-muscles-of-the-head-neck-and-back/)
- [NCBI Bookshelf·面部肌肉与口角汇合区](https://www.ncbi.nlm.nih.gov/sites/books/NBK493209/)
- [NCBI Bookshelf·表情肌附着和动作对照表](https://www.ncbi.nlm.nih.gov/books/NBK603755/table/article-156219.table1/)
- [NCBI Bookshelf·眼睑运动与提上睑肌](https://www.ncbi.nlm.nih.gov/books/NBK482428/?report=printable)

## trunk 颈肩、背部与腹壁的层次

胸锁乳突肌从胸骨和锁骨内侧斜向耳后乳突，斜方肌从后颈和背中线展向肩带。两条腹直肌沿白线两侧纵行，腱划的数量和位置存在差异。腹外斜肌、腹内斜肌与腹横肌由浅入深组成侧腹壁的肌层。

竖脊肌群沿脊柱两旁纵行，参与躯干伸展和侧屈。背阔肌由下背等处向上外方汇聚至肱骨，使背部轮廓与上臂位置相关。腹直肌从耻骨上行至剑突和肋软骨，腹外斜肌的大部分肌束向内下方走行，更深处的腹内斜肌和腹横肌走向不同。扁肌的腱膜参与形成腹直肌鞘和中线白线。腱划横过腹直肌，长度与左右对应情况都有变化。

工坊在正面观察颈侧肌束、胸廓下缘和骨盆上缘，斜侧观察胸廓转入侧腹时的体积，背面再看肩胛区到腰部的收放。若腹部出现多条平行横沟，先看是否越过腹直肌外缘延伸到两侧。跨越整圈、等距同深的痕迹应复核网格分段、衣物边界或阴影。肌理较弱时保留宽缓转折即可，表现较强时仍须区分浅表肌腹、腱膜与深层结构。

### 来源

- [OpenStax《Anatomy & Physiology》颈肌与背部肌群](https://pressbooks-dev.oer.hawaii.edu/anatomyandphysiology/chapter/axial-muscles-of-the-head-neck-and-back/)
- [OpenStax《Anatomy & Physiology》腹壁与胸廓肌群](https://pressbooks-dev.oer.hawaii.edu/anatomyandphysiology/chapter/axial-muscles-of-the-abdominal-wall-and-thorax/)
- [NCBI Bookshelf·前外侧腹壁的肌层、腱膜与白线](https://www.ncbi.nlm.nih.gov/books/NBK525975/)
- [《Tendinous Inscriptions of the Rectus Abdominis》腹直肌腱划的解剖变异综述](https://pmc.ncbi.nlm.nih.gov/articles/PMC6173272/)
- [OpenStax《Anatomy & Physiology》背阔肌与肩带](https://pressbooks-dev.oer.hawaii.edu/anatomyandphysiology/chapter/muscles-of-the-pectoral-girdle-and-upper-limbs/)

## arm 从三角肌到腕部的肌腹与肌腱

三角肌起于锁骨外侧、肩峰和肩胛冈，向下汇聚到肱骨外侧。肱二头肌参与屈肘与前臂旋后，深面的肱肌参与屈肘，肱三头肌经尺骨鹰嘴伸肘。前臂的长肌腱跨腕延入手指，掌向随前臂旋转变化。

三角肌中部参与外展，前后部还分别参与肩屈和肩伸。上臂前群中，肱二头肌止于桡骨粗隆等处，肱肌止于尺骨，前臂旋转时两者的受力条件并不相同。肱桡肌从肱骨外侧沿前臂桡侧走向腕上方，屈肘时参与发力。手指的长屈肌、长伸肌把较大的肌腹留在前臂，远端肌腱向掌侧或背侧分布。

工坊观察肩头外缘如何逐渐汇入上臂，正面找肘窝，斜侧看上臂前群和前臂桡侧肌腹交错，背面追踪肱三头肌到鹰嘴。若肘部像两根圆柱拼接，先查看肘窝和肘尖是否被一条水平沟同时截断。保留鹰嘴的位置，分别调整屈侧压缩和伸侧转折。若腕部过粗，检查前臂肌腹是否一直延续到掌根，避免把所有手指肌腱表现成同宽突起。

### 来源

- [NCBI Bookshelf·三角肌起止与分部作用](https://www.ncbi.nlm.nih.gov/books/NBK537056/)
- [NCBI Bookshelf·桡尺骨上的肌肉附着点](https://www.ncbi.nlm.nih.gov/sites/books/NBK545260/)
- [OpenStax《Anatomy & Physiology》肩带、上臂、前臂与手部肌群](https://pressbooks-dev.oer.hawaii.edu/anatomyandphysiology/chapter/muscles-of-the-pectoral-girdle-and-upper-limbs/)
- [NCBI Bookshelf·手部运动与前臂肌腱](https://www.ncbi.nlm.nih.gov/books/NBK279362/)

## leg 髋、膝、踝之间的跨关节肌

臀大肌参与伸髋，臀中肌参与外展并在单腿支撑时稳定骨盆。股四头肌伸膝，其中股直肌还可屈髋。大腿后群参与屈膝。腓肠肌跨膝和踝，比目鱼肌不跨膝，两者经跟腱参与踝跖屈。

股直肌位于大腿前面较浅层，股中间肌在其深面，股内侧肌和股外侧肌分居两侧。这组肌肉通过股四头肌腱、髌骨和髌韧带把力传到胫骨粗隆。大腿后侧的半腱肌、半膜肌和股二头肌长头跨髋与膝，股二头肌短头只跨膝。小腿前侧的胫骨前肌参与踝背屈，后方腓肠肌两头覆盖比目鱼肌的一部分，向下汇入跟腱。

工坊先从正面查大腿前群到髌骨两侧的过渡，斜侧区分小腿前缘与后群隆起，背面沿小腿肌腹追到跟腱和足跟。比较两帧提踵动作时，即便踝角相同，屈膝也会改变腓肠肌的长度条件。观察膝角、踝角和负重脚后，再安排小腿后侧明暗。若膝后与踝后都挤出相同的圆团，检查是否把肌腹一直延长到跟骨，或把屈膝时的软组织接触画成了新增肌块。

### 来源

- [OpenStax《Anatomy & Physiology》骨盆带与下肢肌群](https://pressbooks-dev.oer.hawaii.edu/anatomyandphysiology/chapter/appendicular-muscles-of-the-pelvic-girdle-and-lower-limbs/)
- [NCBI Bookshelf·臀中肌与单腿支撑](https://www.ncbi.nlm.nih.gov/books/NBK557509/)
- [NCBI Bookshelf·股直肌与伸膝装置](https://www.ncbi.nlm.nih.gov/books/NBK539897/?report=printable)
- [NCBI Bookshelf·腓肠肌与小腿后群](https://www.ncbi.nlm.nih.gov/books/NBK532946/)
- [《Reciprocal activation of gastrocnemius and soleus motor units》屈膝时肌束长度与肌肉募集](https://pmc.ncbi.nlm.nih.gov/articles/PMC4208651/)

## shoulder 抬臂时的肩胛运动与腋窝前后壁

抬臂涉及盂肱关节运动与肩胛骨沿胸廓的转动。肩胛上回旋、后倾随抬臂过程和个体而异。腋前襞主要由胸大肌形成，腋后襞可见背阔肌与大圆肌的影响。检查前后壁在不同视角下如何过渡到上臂。

肩峰属于肩胛骨，肩部外形还受三角肌包覆。前锯肌与斜方肌各部分参与控制肩胛运动。画面里肩峰移动与肱骨长轴转动并非简单的一一对应。肩胛运动的研究报告存在个体差异，测量坐标系也会影响角度描述。因此不宜用一个固定的肩肱节律比值判断所有风格化角色。

工坊复核　前斜视角看锁骨外端、肩头与腋前襞的衔接，后斜视角看肩背和腋后襞。若抬臂时整团肩肌随上臂硬转、腋底突然形成尖洞，分别记录肩头外轮廓与腋壁的变化。在隐藏服装的画面上确认人体证据，再交给所属局部处理。只有单独上衣也存在的衣缘外鼓由服装修形检查，保持人体和布料的修改权限分开。

### 来源

- [肩胛运动变异的系统综述与多层元回归（2025）](https://pmc.ncbi.nlm.nih.gov/articles/PMC12398250/)
- [Ultrasound imaging of the axilla，腋窝四壁与肌肉](https://pmc.ncbi.nlm.nih.gov/articles/PMC10175532/)
- [StatPearls，Anatomy, Shoulder and Upper Limb, Axilla](https://www.ncbi.nlm.nih.gov/books/NBK547723/)
- [Scapular Stabilization for Shoulder Pain，肩胛上回旋的肌肉协作](https://pmc.ncbi.nlm.nih.gov/articles/PMC11788122/)

## knee 髌骨滑动与腘窝边界

膝前髌骨位于股四头肌腱内，经髌韧带连到胫骨粗隆。屈伸时它相对股骨滑动并改变朝向。膝后腘窝上外侧邻股二头肌，上内侧邻半腱肌和半膜肌，下方是腓肠肌内外侧头。前方骨点与后方软组织需分别观察。

髌骨和股骨滑车之间的接触位置随膝屈曲而变化。髌骨影响伸膝装置的力臂，不能把它当成固定在大腿表面的圆片。腘窝深部含血管、神经和脂肪，上述肌腱边界在体表的清晰程度也随屈曲角和皮下组织变化。解剖图的菱形边界不要求完整印在皮肤表面。

工坊复核　从膝前斜面追股四头肌腱、髌骨到胫骨粗隆的方向，侧面核对膝前投影是否自然移动。膝后用后斜视角判断屈曲时大腿与小腿互相靠近造成的遮挡，再看正后及两侧的折线是否贯穿。若折角只在蒙皮步骤偏大，最终保持帧已恢复，则避免重复削平。若尖折持续存在，按首次持续出现的工序及允许参数处理，再复核髌骨、小腿和大腿的过渡。

### 来源

- [StatPearls，髌骨及伸膝装置](https://www.ncbi.nlm.nih.gov/books/NBK519534/)
- [Patellofemoral Mechanics，髌股关节运动与接触综述](https://pmc.ncbi.nlm.nih.gov/articles/PMC7251040/)
- [StatPearls，Popliteal Region 的腘窝四界与内容物](https://www.ncbi.nlm.nih.gov/sites/books/NBK532891/)

## calf 小腿三头肌、跟腱与后跟

腓肠肌跨膝、踝两处，既能参与屈膝也能使踝跖屈。深层比目鱼肌主要跨踝，两者的腱性结构经跟腱连至跟骨。比较小腿肚到后跟的轮廓时需同时看膝角与踝角，肌腹隆起程度不能直接换算为肌力。

腓肠肌内外侧头起自股骨远端附近，比目鱼肌从胫腓骨后侧等处起始。屈膝会改变腓肠肌跨膝部分的长度条件，对比目鱼肌没有相同的直接影响。跟腱由多个来源的腱束组成，走行和附着具有空间结构。从外形只能看肌腹收窄与跟腱接入后跟的总体趋势，难以辨认单束腱的精确深度或张力。

工坊复核　先从后斜看小腿上段内外侧头，再沿小腿后侧向下找到踝后窄段和后跟。若剪影到踝部突然缩成尖角，切到侧面判断是实体体积不足、跟腱过深还是近侧踝遮挡。比较同一侧发力和保持帧，不能把承重腿与悬空腿的差异一概判成不对称。修跟腱后同时复核小腿轮廓、内外踝和后跟位置。

### 来源

- [StatPearls，小腿后群的起止与作用](https://www.ncbi.nlm.nih.gov/sites/books/NBK537340/)
- [Foundational Principles and Adaptation of the Achilles Tendon，小腿三头肌与跟腱结构](https://pmc.ncbi.nlm.nih.gov/articles/PMC9410084/)
- [The anatomical footprint of the Achilles tendon，跟腱在跟骨的附着解剖](https://pubmed.ncbi.nlm.nih.gov/25274919/)

## bijoint 跨关节肌的长度变化

股二头肌长头跨髋膝，腓肠肌跨膝踝。应同时核对相邻关节，不能用膝角单独推断所有肌群的收缩。

被动拉伸实验发现，髋位影响股二头肌长头肌束及肌腱单元长度。肌束长度、路径长度与主动发力是不同量。实验没有提供本角色的激活曲线。

工坊将沿体表采样的路径缩短量用于调节形变支撑，独立记录髋、膝、踝姿态。只标注相对长度，不把它转换为生理肌力。

### 来源

- [Biceps femoris fascicle length during passive stretching](https://pubmed.ncbi.nlm.nih.gov/29223017/)
- [NCBI Bookshelf · Anatomy, Bony Pelvis and Lower Limb · Popliteal Region](https://www.ncbi.nlm.nih.gov/sites/books/NBK532891/)

## routing 附着、途经点与肌腱绕行

沿近端、关节两侧和远端定义连续路径。腱缘沿路径过渡到肌腹，避免把一串不相连的高光当成一条肌腱。

OpenSim 支持固定点、按关节坐标启用的途经点、移动点和绕行几何。直接连接两端可能穿过关节，也可能遗漏转折。

这里用网格材料坐标和分段路径近似组织走向。测量静止与姿态下的分段长度，路径断裂时退回建模节点。无骨面和附着点分割时，不声称已还原肌腱实际绕行。

### 来源

- [OpenSim · Muscle Editor，路径点与绕行物体](https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim/pages/53090145)
- [NCBI Bookshelf · Anatomy, Bony Pelvis and Lower Limb · Popliteal Region](https://www.ncbi.nlm.nih.gov/sites/books/NBK532891/)

## contact 形变、接触与体积的区别

局部体积守恒仍可能产生夹点。要分别检查接触、自交、边长变化和体积向何处转移。

体积组织模拟需要内部结构、材料及相互作用条件。表面模型只能估计外壳的运动，净体积接近零也可能是两个局部误差相互抵消。

工坊锁定网格补片边界后核对有向体积差，并沿两侧路径分开比较压缩。没有分割数据和材料标定时，不把外壳解读为有限元肌肉仿真。

### 来源

- [Teran 等 · Creating and Simulating Skeletal Muscle from the Visible Human Data Set](https://physbam.stanford.edu/papers/stanford2004-06.pdf)
- [OpenSim · Muscle Editor，路径点与绕行物体](https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim/pages/53090145)
