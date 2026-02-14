你现在正在创作一个名为 DEEPCAMERA 的项目。

代码规范：
 - 单个文件代码长度不能超过300行
 - 每个函数功能必须单一
 - 对于长代码，你自由将其划分为多个文件，并且用一个合适名称的目录存储
 - 自由并且积极的使用和完成网络搜索
 - 积极使用方便的库，并且积极下载方便的库。
 - 使用spark模型：当你在处理一个繁琐的任务时，你必须主动识别出接下来的任务它是一个低级的、谁都可以做好的简单的任务，这个时候你需要使用spark模型。它是一个速度飞快的专门用来处理简单任务的模型。调用方式：codex exec --skip-git-repo-check -m gpt-5.3-codex-spark -c reasoning_effort=\"high\" "你的任务"
 - 你需要在修改之后更新AGENTS.md中的项目架构，以确保模型能够实时的获取到最新的项目架构信息。


技术要点：
 - 优先使用GPU加速
 - 深度与预览链路依赖 `opencv-python`（缺失时深度服务自动跳过）

项目架构：
 - /stream 通过局域网打开一个http服务器，手机点进去经过同意后将摄像头流画面在本机实时抓取并处理。使用基于MTXServer的服务器实现。
 - /stream/mediamtx.py 管理MediaMTX进程；优先复用已存在的本地RTSP服务，默认避开8000/8001的RTP端口，并在启动后做存活检查避免READY误报
 - /stream/network.py 局域网IP探测与证书主机名收集；Windows下PowerShell输出使用多编码回退解码，避免GBK异常
 - /stream/tls.py TLS证书与HTTPS封装；依赖 `cryptography` 生成自签名证书，缺失时自动降级HTTP启动
 - /stream_runtime 存放流解码的当前帧图片
 - /analysis 数据处理器文件夹
 - /analysis/decoder 解码器，将图片解码为可用数据
 - /analysis/depth 景深算法器，
 - /analysis/depth/monodepth2/runtime.py Monodepth2运行时；输入预处理改为letterbox等比缩放并在输出阶段去padding还原，避免竖屏画面强拉伸导致深度失真
 - /analysis/depth/DfM depth from motion，根据图像来计算景深
- /analysis/depth/dfm/video_cli.py 离线视频输入接口；支持dfm/monodepth2后端、GPU设备检测与推理进度显示，并导出MP4深度视频（默认并行推理参数：workers=6, chunk=16；默认最多编码1000帧，`--full` 编码全部帧）
- /analysis/depth/dfm/video_transcode.py 视频转码执行器；monodepth2路径采用BGR直传与无渲染灰度深度写盘，避免JPEG往返开销
- /analysis/depth/dfm/video_monodepth2_parallel.py Monodepth2分块并行执行器；支持多worker推理并按块序写回
- /analysis/depth/dfm/video_writer.py 基于FFmpeg管道输出MP4；按 h264_nvenc -> h264_qsv -> h264_amf -> libx264 自动回退，硬编可用性探测使用1080p样本避免小分辨率误判
- /analysis/cv2/high_gray_regions.py 连通域检测脚本（新算法）；默认先锐化再fastNlMeans去噪，支持阈值/LoG检测、暗/亮目标模式、播放器上下条抑制、面积/长宽比过滤，并可导出掩码与框选标注图
 - /analysis/depth/map 三维点云地图，记录位置信息和三维角度高度。用于算法跟踪。
 - /visualization 数据可视化，打开一个http的另一个端口，把数据渲染上去。
 - /visualization/render 渲染器
 - /visualization/render/raw 原始图像渲染
 - /visualization/src 渲染器前端代码
 - main.py 项目入口，执行时启动所有功能
 - requirements-depth-monodepth2.txt 深度感知与OpenCV运行时依赖清单（含 `cryptography` 用于TLS证书生成）
 - /kalman/main.py Kalman滤波交互可视化；支持Q/R滑块调整，并在图内实时显示RMSE。
文件的注意事项：
 - /kalman/q_gaussian_demo.py 过程噪声分布可视化脚本；绘制 w_k~N(0,Q) 的二维等高线与2σ椭圆，支持 q/dt 滑块交互。
 - /kalman/q_gaussian_demo.py 图右侧显示Kalman过程噪声模型公式与Q矩阵数值，并随滑块实时刷新。
 - /kalman/q_gaussian_demo.py 右侧公式文本采用Matplotlib MathText（LaTeX风格）渲染。
 - /kalman/q_gaussian_demo.py 矩阵公式使用MathText兼容写法（不使用\\begin{bmatrix}），避免TkAgg渲染报错。
 - /kalman/q_gaussian_demo.py 右侧新增多元高斯原始密度公式 p(w)=1/sqrt((2pi)^n|Q|)*exp(-0.5*w^T Q^-1 w)。
 - /kalman/q_gaussian_demo.py F与Q公式及当前Q数值均改为矩阵排版（MathText兼容矩阵语法）。

 - /kalman/q_gaussian_demo.py 为兼容TkAgg/MathText，F与Q改为纯文本矩阵排版；其余公式保留LaTeX风格。
问题修复建议：
 - 
 - /kalman/q_gaussian_demo.py 启用Matplotlib usetex真实LaTeX渲染（含amsmath），F/Q与当前Q使用bmatrix矩阵排版；运行时自动追加MiKTeX路径。
- /analysis/cv2/rtv.py RTV风格掩码平滑脚本；使用rolling guidance（双边迭代）对mask去纹理并可二值化输出。
- /analysis/cv2/white_point_clusters.py 白点九宫格聚类脚本；按8邻域连通将白点合并为团块，并用不同颜色输出可区分聚类图。
- /analysis/cv2/white_point_clusters.py 新增开口线段剔除：基于骨架端点检测，默认删除非闭合线段后再进行聚类着色。
- /analysis/cv2/white_point_clusters.py 过滤规则已切换为默认删除闭合团块、保留非闭合线段（可通过 --no-drop-closed-clusters 关闭）。
- /analysis/cv2/line_cycle_filter.py 连通块图过滤脚本；对闭运算mask做骨架图特征分析（环检测+端点/分叉统计），可删除闭环与单像素宽线段并输出叠加图。
- /analysis/cv2/line_cycle_filter.py 默认行为已调整：delete-cycles默认关闭，仅删除判定为单像素宽(simple line)的线段。
- /analysis/cv2/line_cycle_filter.py 默认改为仅删除单像素宽闭合环（delete-cycles=true, delete-simple-lines=false, single-pixel-only=true）。
- /analysis/cv2/line_cycle_filter.py 单像素判定更新为比例阈值（--single-pixel-ratio，默认0.7）：连通块中>=70%区域为单像素宽即可按单像素处理。
- /analysis/cv2/line_cycle_filter.py 已切换为默认删除所有单像素宽部分（像素级剔除），不再默认删除闭环。
- /analysis/cv2/line_cycle_filter.py 新增 --keep-only-cycles：先移除单像素纹理后，仅保留成环连通域并删除所有不成环像素。
- /analysis/cv2/line_cycle_filter.py --keep-only-cycles 已改为严格像素级：仅保留环核心像素，所有不成环像素（含环尾）直接删除，不受单像素判定影响。
- /analysis/cv2/line_cycle_filter.py 新增 area-open-min 连通域面积阈值预过滤（connectedComponentsWithStats），可先删小碎点再做环检测。
- /analysis/cv2/remove_rings.py 专用移除环脚本；基于连通域+轮廓层级孔洞检测删除整块环结构，不做骨架裁剪以避免粗环被误拆。
- /analysis/cv2/remove_rings.py 新增 --mode remove-non-rings：基于连通域孔洞检测删除非环连通域，仅保留环结构。
- /analysis/cv2/ring_locator.py 环定位与编号脚本；基于 findContours(RETR_CCOMP)+hierarchy父子轮廓关系识别带洞目标，输出每个环的编号与中心坐标标注图。
- /analysis/cv2/main.py CV2统一工作流入口；串联 LoG->闭运算->移除单像素->移除非环(保环)->环编号输出，并一次性导出中间与最终结果。
- /analysis/cv2/main.py 已支持视频输入与内置MP4导出（final_mask/final_labeled）；LoG默认sigma调整为1.2，可通过--log-sigma覆盖。
- /analysis/cv2/main.py 新增 --compute-backend（auto/cuda/opencl/cpu）；在不改变处理流程前提下优先走GPU/UMat算子并自动回退CPU。
- /analysis/cv2/main.py 视频链路按BGR帧内存直传处理，不落地JPG临时帧。
- /analysis/cv2/gpu_ops.py CV2算子后端封装；覆盖灰度转换、unsharp、LoG、闭运算、去噪的CUDA/OpenCL实现及CPU回退。
- /analysis/cv2/opencv_bootstrap.py 本地OpenCV引导器；优先加载 `analysis/depth/dfm/opencv-4.12.0-windows/opencv/build`（或 `DEEPCAMERA_OPENCV_ROOT`）并注入DLL路径。
- /third_party/opencv_cuda12_install_min OpenCV 4.12 CUDA 12.4 �������� vc17/bin CUDA DLL ��������analysis/cv2 Ĭ�ϴӴ�·�����ء�
- /analysis/cv2/opencv_bootstrap.py �Ѹ���Ϊ CUDA ��������Ĭ�� root ָ�� third_party/opencv_cuda12_install_min����Ԥ����ϵͳ VC runtime��MSVCP140/VCRUNTIME140/VCRUNTIME140_1/CONCRT140������ֱ�Ӽ��� cv2*.pyd������ Conda cv2/__init__.py ��� runtime ��ͻ��
- OpenCV Python ���������ѹر� WITH_AVIF������ avif.dll ����ʱ����ȱʧ���µ���ʧ�ܡ�
- /analysis/cv2/main.py ͼ������Ƶͳһ��Ϊ BGR ���ô��ݣ�ͼ��·�����ٵ����Ҷȶ�ͼ��ͳһͨ�� bgr_to_gray(backend) ת����
- /analysis/cv2/gpu_ops.py ���� remove_single_pixel_parts(mask, backend)��CUDA/UMat ��������̬ѧ��ʴ���е������߽����޳���ʧ���Զ����� CPU distanceTransform ��ȷ·����
- /analysis/cv2/main.py �������޳��ѽ��� backend-aware ·����Ĭ�Ͽ��� --compute-backend ʹ�� GPU��
- /analysis/cv2/main.py ������Ƶ�����������ʵʱ��ʾ processed/total���ٷֱȡ�����FPS�� backend=cuda/opencl/cpu�����ڿ�ʼ�׶δ�ӡ processing_backend��
- /analysis/cv2/native/cc_ring_cuda.cpp ���� pybind11 C++ ��չ���� CUDA connectedComponents(BKE) ����ͨ���ţ����� C++ ��ִ�л��׶��ж������������
- /analysis/cv2/native/setup.py ����������չ�����ű���build_ext --inplace�������� OpenCV CUDA ������ `analysis.cv2.native._cc_ring_cuda`��
- /analysis/cv2/native_ring_filter.py ���� Python �ŽӲ㣺���ȼ��� native ��չ��ʧ���Զ����˴� Python��֧�� `DEEPCAMERA_CV2_NATIVE_DISABLE=1` ǿ�ƹر� native��
- /analysis/cv2/remove_rings.py �� `_filter_by_ring_components` �ѽ��� native ����·����ʵ�� CUDA ��ͨ����ٲ�����ԭ�ӿڲ��䡣
- /analysis/cv2/gpu_ops.py �޸� CUDA ȥ����ã�`cv2.cuda.fastNlMeansDenoising` ��Ϊ�ؼ��ֲ�����search_window/block_size���������� Python �󶨲���λ�ε����쳣���� CPU��
- /analysis/cv2/main.py `--strip-player` Ĭ��ֵ�Ѹ�Ϊ false����Ƶ/ͼ����Ĭ�ϲ��ٲõ����¼�ⷶΧ������ָ�����ʽ�� `--strip-player`��
