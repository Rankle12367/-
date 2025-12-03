import streamlit as st
import pandas as pd
import numpy as np
from streamlit_option_menu import option_menu
import warnings
import sys
import os

# 添加路径支持
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

try:
    from modules.data_loader import DataLoader

    st.success("模块导入成功！")
except ImportError as e:
    st.error(f"模块导入失败: {e}")
    st.info("请检查modules文件夹是否存在")

warnings.filterwarnings('ignore')

# 导入自定义模块
from modules.data_loader import DataLoader
from modules.data_processor import DataProcessor
from modules.analyzer import DataAnalyzer
from modules.visualizer import DataVisualizer
from modules.ml_model import MLModel
from modules.insights import InsightGenerator
from modules.feature_selector import FeatureSelector


class DataAnalysisPlatform:
    """智能数据分析与可视化平台主类"""

    def __init__(self):
        self.data_loader = DataLoader()
        self.data_processor = DataProcessor()
        self.analyzer = DataAnalyzer()
        self.visualizer = DataVisualizer()
        self.ml_model = MLModel()
        self.insight_generator = InsightGenerator()
        self.feature_selector = FeatureSelector()

        # 初始化session state
        if 'current_data' not in st.session_state:
            st.session_state.current_data = None
        if 'processed_data' not in st.session_state:
            st.session_state.processed_data = None
        if 'analysis_results' not in st.session_state:
            st.session_state.analysis_results = {}
        if 'selected_features' not in st.session_state:
            st.session_state.selected_features = None

    def setup_page(self):
        """设置页面配置"""
        st.set_page_config(
            page_title="智能数据分析平台",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )

        # 自定义CSS样式
        st.markdown("""
        <style>
        .main-header {
            font-size: 2.5rem;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
        }
        .section-header {
            font-size: 1.5rem;
            color: #2e86ab;
            margin-top: 1.5rem;
            margin-bottom: 1rem;
        }
        .metric-card {
            background-color: #f0f2f6;
            padding: 1rem;
            border-radius: 10px;
            border-left: 5px solid #1f77b4;
        }
        .feature-selection-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 1rem;
            border-radius: 10px;
            margin: 0.5rem 0;
        }
        </style>
        """, unsafe_allow_html=True)

    def render_sidebar(self):
        """渲染侧边栏"""
        with st.sidebar:
            st.markdown('<div class="main-header">📊 智能数据分析平台</div>', unsafe_allow_html=True)

            # 功能导航菜单
            selected = option_menu(
                menu_title="功能导航",
                options=["数据导入", "数据概览", "数据预处理", "探索性分析",
                         "数据可视化", "机器学习", "智能洞察", "关于"],
                icons=["cloud-upload", "clipboard-data", "gear", "search",
                       "bar-chart", "cpu", "lightbulb", "info-circle"],
                default_index=0,
                styles={
                    "container": {"padding": "5px", "background-color": "#f8f9fa"},
                    "icon": {"color": "orange", "font-size": "18px"},
                    "nav-link": {"font-size": "16px", "text-align": "left", "margin": "0px"},
                    "nav-link-selected": {"background-color": "#1f77b4"},
                }
            )

            # 数据信息面板
            if st.session_state.current_data is not None:
                st.markdown("---")
                st.markdown("### 📁 当前数据")
                st.write(
                    f"**维度**: {st.session_state.current_data.shape[0]} 行 × {st.session_state.current_data.shape[1]} 列")

                numeric_cols = st.session_state.current_data.select_dtypes(include=[np.number]).columns.tolist()
                categorical_cols = st.session_state.current_data.select_dtypes(include=['object']).columns.tolist()

                st.write(f"**数值列**: {len(numeric_cols)}")
                st.write(f"**类别列**: {len(categorical_cols)}")

                missing_values = st.session_state.current_data.isnull().sum().sum()
                st.write(f"**缺失值**: {missing_values}")

                # 显示特征选择状态
                if st.session_state.selected_features is not None:
                    st.markdown("---")
                    st.markdown("### 🎯 特征选择")
                    st.write(f"**已选择特征**: {len(st.session_state.selected_features)} 个")
                    if st.button("清除特征选择", use_container_width=True):
                        st.session_state.selected_features = None
                        st.rerun()

            st.markdown("---")
            st.markdown("### 🛠️ 快速操作")
            if st.button("生成示例数据", use_container_width=True):
                self.generate_sample_data()
            if st.button("特征选择分析", use_container_width=True):
                if st.session_state.current_data is not None:
                    st.session_state.show_feature_selection = True
                    st.rerun()
                else:
                    st.warning("请先导入数据")
            if st.button("清除数据", use_container_width=True):
                self.clear_data()

        return selected

    def generate_sample_data(self):
        """生成示例数据"""
        np.random.seed(42)
        n_samples = 1000

        # 创建示例数据集
        dates = pd.date_range('2024-01-01', periods=n_samples, freq='D')
        sample_data = pd.DataFrame({
            '日期': dates,
            '销售额': np.random.normal(10000, 2000, n_samples).cumsum() +
                      np.sin(np.arange(n_samples) * 0.1) * 5000,
            '客户数量': np.random.poisson(50, n_samples),
            '平均订单价值': np.random.normal(200, 50, n_samples),
            '广告支出': np.random.exponential(1000, n_samples),
            '地区': np.random.choice(['北京', '上海', '广州', '深圳', '杭州'], n_samples,
                                     p=[0.3, 0.25, 0.2, 0.15, 0.1]),
            '产品类别': np.random.choice(['电子产品', '服装', '食品', '家居', '图书'], n_samples),
            '客户评分': np.random.uniform(3, 5, n_samples),
            '网站流量': np.random.poisson(1000, n_samples),
            '转化率': np.random.beta(5, 95, n_samples) * 100
        })

        st.session_state.current_data = sample_data
        st.session_state.processed_data = sample_data.copy()
        st.success("✅ 示例数据生成成功！")

    def clear_data(self):
        """清除数据"""
        st.session_state.current_data = None
        st.session_state.processed_data = None
        st.session_state.analysis_results = {}
        st.session_state.selected_features = None
        st.success("✅ 数据已清除")

    def render_data_import_page(self):
        """渲染数据导入页面"""
        st.markdown('<div class="section-header">📁 数据导入</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("上传数据文件")

            uploaded_file = st.file_uploader(
                "选择数据文件",
                type=['csv', 'xlsx', 'json'],
                help="支持 CSV、Excel、JSON 格式文件"
            )

            if uploaded_file is not None:
                success, data = self.data_loader.load_data(uploaded_file)
                if success:
                    st.session_state.current_data = data
                    st.session_state.processed_data = data.copy()
                    st.success("✅ 数据加载成功！")

                    # 显示数据预览
                    st.subheader("数据预览")
                    st.dataframe(data.head(10), use_container_width=True)
                else:
                    st.error("❌ 数据加载失败，请检查文件格式")

        with col2:
            st.subheader("快速开始")

            # 示例数据选项
            st.info("💡 还没有数据？使用我们的示例数据快速体验平台功能")

            if st.button("🚀 生成销售数据", use_container_width=True):
                self.generate_sample_data()

            if st.button("📈 生成股票数据", use_container_width=True):
                self.generate_stock_data()

            if st.button("👥 生成用户数据", use_container_width=True):
                self.generate_user_data()

    def generate_stock_data(self):
        """生成股票示例数据"""
        np.random.seed(42)
        dates = pd.date_range('2024-01-01', periods=250, freq='D')

        # 模拟股票价格（几何布朗运动）
        returns = np.random.normal(0.001, 0.02, 250)
        prices = 100 * np.exp(np.cumsum(returns))

        stock_data = pd.DataFrame({
            '日期': dates,
            '开盘价': prices * (1 + np.random.normal(0, 0.01, 250)),
            '最高价': prices * (1 + np.abs(np.random.normal(0, 0.015, 250))),
            '最低价': prices * (1 - np.abs(np.random.normal(0, 0.015, 250))),
            '收盘价': prices,
            '成交量': np.random.poisson(1000000, 250),
            '股票代码': 'AAPL'
        })

        st.session_state.current_data = stock_data
        st.session_state.processed_data = stock_data.copy()
        st.success("✅ 股票数据生成成功！")

    def generate_user_data(self):
        """生成用户行为示例数据"""
        np.random.seed(42)
        n_users = 500

        user_data = pd.DataFrame({
            '用户ID': range(1, n_users + 1),
            '年龄': np.random.randint(18, 65, n_users),
            '性别': np.random.choice(['男', '女'], n_users, p=[0.55, 0.45]),
            '城市': np.random.choice(['北京', '上海', '广州', '深圳', '成都', '武汉'], n_users),
            '注册日期': pd.date_range('2023-01-01', periods=n_users, freq='D'),
            '最后登录日期': pd.date_range('2024-01-01', periods=n_users, freq='D'),
            '总订单数': np.random.poisson(8, n_users),
            '总消费金额': np.random.exponential(1000, n_users),
            '平均评分': np.random.uniform(3.5, 5.0, n_users),
            '活跃天数': np.random.poisson(45, n_users),
            '会员等级': np.random.choice(['普通', '白银', '黄金', '铂金'], n_users, p=[0.6, 0.25, 0.1, 0.05])
        })

        st.session_state.current_data = user_data
        st.session_state.processed_data = user_data.copy()
        st.success("✅ 用户数据生成成功！")

    def render_data_overview_page(self):
        """渲染数据概览页面"""
        if st.session_state.current_data is None:
            st.warning("⚠️ 请先导入数据")
            return

        st.markdown('<div class="section-header">📋 数据概览</div>', unsafe_allow_html=True)

        data = st.session_state.current_data

        # 关键指标卡片
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("总行数", f"{data.shape[0]:,}")
        with col2:
            st.metric("总列数", data.shape[1])
        with col3:
            missing_total = data.isnull().sum().sum()
            st.metric("缺失值总数", missing_total)
        with col4:
            duplicate_count = data.duplicated().sum()
            st.metric("重复行数", duplicate_count)

        # 特征选择建议
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_columns) > 10:
            st.markdown("---")
            st.info("💡 检测到较多数值型特征，建议使用特征选择功能优化分析效果")
            if st.button("🚀 前往特征选择"):
                st.session_state.show_feature_selection = True
                st.rerun()

        # 数据类型分布
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("数据类型分布")
            dtype_info = self.analyzer.get_data_type_info(data)
            fig_dtype = self.visualizer.create_data_type_chart(dtype_info)
            st.plotly_chart(fig_dtype, use_container_width=True)

        with col2:
            st.subheader("数据质量概览")
            quality_info = self.analyzer.get_data_quality_info(data)

            for col, info in quality_info.items():
                with st.expander(f"{col} - {info['dtype']}"):
                    st.write(f"缺失值: {info['missing']} ({info['missing_percent']:.1f}%)")
                    st.write(f"唯一值: {info['unique']}")
                    if info['dtype'] == 'numeric':
                        st.write(f"范围: {info['min']:.2f} ~ {info['max']:.2f}")

        # 数据预览
        st.subheader("数据预览")
        tab1, tab2, tab3 = st.tabs(["前10行", "后10行", "随机10行"])

        with tab1:
            st.dataframe(data.head(10), use_container_width=True)
        with tab2:
            st.dataframe(data.tail(10), use_container_width=True)
        with tab3:
            st.dataframe(data.sample(10), use_container_width=True)

        # 描述性统计
        st.subheader("描述性统计")
        st.dataframe(data.describe(), use_container_width=True)

    def render_data_preprocessing_page(self):
        """渲染数据预处理页面"""
        if st.session_state.current_data is None:
            st.warning("⚠️ 请先导入数据")
            return

        st.markdown('<div class="section-header">⚙️ 数据预处理</div>', unsafe_allow_html=True)

        data = st.session_state.current_data.copy()

        tab1, tab2, tab3, tab4, tab5 = st.tabs(["缺失值处理", "异常值处理", "数据类型转换", "特征工程", "特征选择"])

        with tab1:
            self._render_missing_values_tab(data)

        with tab2:
            self._render_outliers_tab(data)

        with tab3:
            self._render_data_type_tab(data)

        with tab4:
            self._render_feature_engineering_tab(data)

        with tab5:
            self._render_feature_selection_tab(data)

    def _render_feature_selection_tab(self, data):
        """渲染特征选择标签页"""
        st.subheader("🎯 智能特征选择")

        # 检查是否有数值型列
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_columns) < 2:
            st.warning("⚠️ 需要至少2个数值型列进行特征选择")
            return

        st.info("💡 特征选择可以帮助您自动识别最重要的特征，提高模型性能并减少过拟合风险")

        col1, col2 = st.columns(2)

        with col1:
            target_column = st.selectbox("选择目标变量", numeric_columns)
            n_features = st.slider("选择特征数量", 1, min(20, len(numeric_columns) - 1),
                                   min(5, len(numeric_columns) - 1))

        with col2:
            selection_method = st.selectbox(
                "特征选择方法",
                ["综合方法", "过滤式", "包裹式", "嵌入式", "统计方法"],
                help="综合方法结合了多种方法的优点，推荐使用"
            )

            # 高级选项
            with st.expander("高级选项"):
                enable_cross_validation = st.checkbox("启用交叉验证", value=True)
                random_state = st.number_input("随机种子", value=42, min_value=0, max_value=1000)

        if st.button("🚀 执行特征选择", type="primary", use_container_width=True):
            with st.spinner("正在进行特征选择分析..."):
                try:
                    selected_features, results = self.feature_selector.comprehensive_feature_selection(
                        data, target_column, n_features
                    )

                    # 保存结果到session state
                    st.session_state.selected_features = selected_features
                    st.session_state.feature_selection_results = results

                    # 显示结果
                    self._display_feature_selection_results(selected_features, results, data, target_column)

                except Exception as e:
                    st.error(f"特征选择失败: {str(e)}")

    def _display_feature_selection_results(self, selected_features, results, data, target_column):
        """显示特征选择结果"""
        st.success("✅ 特征选择完成！")

        # 显示选择的特征
        st.subheader("🎯 选择的特征")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="feature-selection-card">', unsafe_allow_html=True)
            st.write("**最终选择的特征:**")
            for i, feature in enumerate(selected_features, 1):
                st.write(f"**{i}. {feature}**")
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            # 特征数量统计
            original_count = len(data.columns) - 1  # 排除目标变量
            selected_count = len(selected_features)
            reduction_percent = (1 - selected_count / original_count) * 100

            st.metric("原始特征数", original_count)
            st.metric("选择特征数", selected_count)
            st.metric("特征减少", f"{reduction_percent:.1f}%")

        # 性能评估
        st.subheader("📊 性能评估")
        try:
            subset_score, baseline_score = self.feature_selector.evaluate_feature_set(
                data, target_column, selected_features
            )

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("基线性能", f"{baseline_score:.4f}")
            with col2:
                st.metric("特征子集性能", f"{subset_score:.4f}")
            with col3:
                change = subset_score - baseline_score
                st.metric("性能变化", f"{change:+.4f}",
                          delta="提升" if change > 0 else "下降")

        except Exception as e:
            st.warning(f"性能评估失败: {str(e)}")

        # 详细结果展示
        st.subheader("🔍 详细分析结果")

        # 过滤式方法结果
        if '过滤式' in results:
            with st.expander("📊 过滤式方法结果"):
                for method_name, method_results in results['过滤式'].items():
                    st.write(f"**{method_name}:**")
                    if hasattr(method_results, 'head'):
                        st.dataframe(method_results.head(10))

        # 嵌入式方法结果
        if '嵌入式' in results:
            with st.expander("⚙️ 嵌入式方法结果"):
                for method_name, method_results in results['嵌入式'].items():
                    st.write(f"**{method_name}:**")
                    if hasattr(method_results, 'head'):
                        st.dataframe(method_results.head(10))

        # 特征重要性可视化 - 修复这里，添加 Plotly 导入检查
        if hasattr(self.feature_selector, 'feature_scores'):
            with st.expander("📈 特征重要性图表"):
                try:
                    import plotly.express as px
                    importance_df = pd.DataFrame({
                        'feature': list(self.feature_selector.feature_scores.keys()),
                        'score': list(self.feature_selector.feature_scores.values())
                    }).sort_values('score', ascending=True).tail(15)

                    fig = px.bar(importance_df, x='score', y='feature',
                                 title='特征综合评分', orientation='h')
                    st.plotly_chart(fig, use_container_width=True)
                except ImportError:
                    st.warning("Plotly 未安装，无法显示图表")
                except Exception as e:
                    st.warning(f"图表生成失败: {str(e)}")

        # 下载结果
        st.subheader("💾 下载结果")
        col1, col2 = st.columns(2)

        with col1:
            # 创建特征列表文件
            features_text = "选择的特征列表:\n\n"
            for i, feature in enumerate(selected_features, 1):
                features_text += f"{i}. {feature}\n"

            st.download_button(
                "📥 下载特征列表",
                features_text,
                "selected_features.txt",
                "text/plain"
            )

        with col2:
            # 创建详细结果CSV
            try:
                results_df = pd.DataFrame({
                    'feature': list(self.feature_selector.feature_scores.keys()),
                    'score': list(self.feature_selector.feature_scores.values())
                }).sort_values('score', ascending=False)
                csv = results_df.to_csv(index=False)

                st.download_button(
                    "📊 下载详细结果",
                    csv,
                    "feature_selection_results.csv",
                    "text/csv"
                )
            except Exception as e:
                st.info("无法生成详细结果文件")

    def _render_missing_values_tab(self, data):
        """渲染缺失值处理标签页"""
        st.subheader("缺失值分析")

        missing_data = data.isnull().sum()
        missing_data = missing_data[missing_data > 0]

        if not missing_data.empty:
            col1, col2 = st.columns(2)

            with col1:
                st.write("存在缺失值的列:")
                st.dataframe(missing_data, use_container_width=True)

            with col2:
                # 缺失值可视化
                fig_missing = self.visualizer.create_missing_values_chart(data)
                st.plotly_chart(fig_missing, use_container_width=True)

            st.subheader("缺失值处理")
            col1, col2, col3 = st.columns(3)

            with col1:
                strategy = st.selectbox(
                    "处理策略",
                    ["不处理", "删除缺失行", "删除缺失列", "填充均值", "填充中位数",
                     "填充众数", "前向填充", "后向填充", "自定义填充"]
                )

            with col2:
                fill_value = None
                target_col = None
                if strategy == "自定义填充":
                    fill_value = st.text_input("填充值", "0")
                elif strategy in ["填充均值", "填充中位数", "填充众数"]:
                    target_col = st.selectbox("选择列", missing_data.index.tolist())

            with col3:
                if st.button("应用处理", use_container_width=True):
                    processed_data = self.data_processor.handle_missing_values(
                        data, strategy, fill_value, target_col
                    )
                    st.session_state.processed_data = processed_data
                    st.success("✅ 缺失值处理完成！")
                    st.rerun()
        else:
            st.success("🎉 数据中没有缺失值！")

    def _render_outliers_tab(self, data):
        """渲染异常值处理标签页"""
        st.subheader("异常值检测")

        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()

        if numeric_columns:
            col1, col2 = st.columns(2)

            with col1:
                selected_column = st.selectbox("选择要检测的列", numeric_columns)
                method = st.selectbox("检测方法", ["IQR方法", "Z-Score方法", "孤立森林"])

            with col2:
                threshold = st.slider("异常值阈值", 1.5, 5.0, 3.0, 0.5)

            if st.button("检测异常值"):
                outliers_info = self.analyzer.detect_outliers(data, selected_column, method.lower(), threshold)

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("异常值数量", outliers_info['outlier_count'])
                    st.metric("异常值比例", f"{outliers_info['outlier_percentage']:.2f}%")

                with col2:
                    # 异常值可视化
                    fig_outliers = self.visualizer.create_outliers_chart(data, selected_column, outliers_info)
                    st.plotly_chart(fig_outliers, use_container_width=True)

                if outliers_info['outlier_count'] > 0:
                    st.subheader("异常值处理")
                    treatment_method = st.selectbox(
                        "处理方法",
                        ["不处理", "删除异常值", "替换为边界值", "替换为中位数", "分箱处理"]
                    )

                    if st.button("应用处理"):
                        processed_data = self.data_processor.handle_outliers(
                            data, selected_column, outliers_info, treatment_method
                        )
                        st.session_state.processed_data = processed_data
                        st.success("✅ 异常值处理完成！")
                        st.rerun()
        else:
            st.info("ℹ️ 没有数值型列可用于异常值检测")

    def _render_data_type_tab(self, data):
        """渲染数据类型转换标签页"""
        st.subheader("数据类型转换")

        col1, col2 = st.columns(2)

        with col1:
            st.write("当前数据类型:")
            dtype_info = pd.DataFrame({
                '列名': data.columns,
                '数据类型': data.dtypes.astype(str)
            })
            st.dataframe(dtype_info, use_container_width=True)

        with col2:
            column_to_convert = st.selectbox("选择要转换的列", data.columns)
            current_dtype = str(data[column_to_convert].dtype)
            st.write(f"当前类型: {current_dtype}")

            new_dtype = st.selectbox("转换为",
                                     ["自动检测", "数值型", "字符串", "日期时间", "类别型"])

            if st.button("执行转换"):
                processed_data = self.data_processor.convert_data_type(
                    data, column_to_convert, new_dtype
                )
                st.session_state.processed_data = processed_data
                st.success("✅ 数据类型转换完成！")
                st.rerun()

    def _render_feature_engineering_tab(self, data):
        """渲染特征工程标签页"""
        st.subheader("特征工程")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("创建新特征")
            feature_type = st.selectbox(
                "特征类型",
                ["数值运算", "日期特征", "分类编码", "文本特征", "聚合特征"]
            )

            if feature_type == "数值运算":
                col1, col2, col3 = st.columns(3)
                with col1:
                    num_col1 = st.selectbox("第一个数值列",
                                            data.select_dtypes(include=[np.number]).columns.tolist())
                with col2:
                    operation = st.selectbox("运算", ["+", "-", "*", "/", "对数", "平方"])
                with col3:
                    if operation in ["+", "-", "*", "/"]:
                        num_col2 = st.selectbox("第二个数值列",
                                                data.select_dtypes(include=[np.number]).columns.tolist())
                    else:
                        num_col2 = None

            if st.button("创建特征"):
                # 特征创建逻辑
                st.info("特征工程功能开发中...")

        with col2:
            st.subheader("特征选择")
            st.info("使用左侧的特征选择标签页进行智能特征选择")

    def render_eda_page(self):
        """渲染探索性分析页面"""
        if st.session_state.current_data is None:
            st.warning("⚠️ 请先导入数据")
            return

        st.markdown('<div class="section-header">🔍 探索性分析</div>', unsafe_allow_html=True)

        data = st.session_state.processed_data if st.session_state.processed_data is not None else st.session_state.current_data

        tab1, tab2, tab3, tab4 = st.tabs(["相关性分析", "分布分析", "趋势分析", "交叉分析"])

        with tab1:
            self._render_correlation_analysis(data)

        with tab2:
            self._render_distribution_analysis(data)

        with tab3:
            self._render_trend_analysis(data)

        with tab4:
            self._render_cross_analysis(data)

    def _render_correlation_analysis(self, data):
        """渲染相关性分析"""
        st.subheader("相关性分析")

        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_columns) >= 2:
            col1, col2 = st.columns(2)

            with col1:
                method = st.selectbox("相关性方法", ["Pearson", "Spearman", "Kendall"])
                fig_corr = self.visualizer.create_correlation_heatmap(data, method.lower())
                st.plotly_chart(fig_corr, use_container_width=True)

            with col2:
                # 强相关性洞察
                corr_matrix = self.analyzer.calculate_correlation(data, method.lower())
                strong_correlations = self.analyzer.get_strong_correlations(corr_matrix)

                st.subheader("强相关性洞察")
                for corr in strong_correlations[:10]:  # 显示前10个
                    col1, col2, col3 = corr
                    st.write(f"**{col1}** ↔ **{col2}**: {col3:.3f}")

                # 下载相关性矩阵
                csv = corr_matrix.to_csv().encode('utf-8')
                st.download_button(
                    "📥 下载相关性矩阵",
                    csv,
                    "correlation_matrix.csv",
                    "text/csv"
                )
        else:
            st.warning("⚠️ 需要至少2个数值型列进行相关性分析")

    def _render_distribution_analysis(self, data):
        """渲染分布分析"""
        st.subheader("分布分析")

        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = data.select_dtypes(include=['object']).columns.tolist()

        col1, col2 = st.columns(2)

        with col1:
            if numeric_columns:
                selected_numeric = st.selectbox("选择数值列", numeric_columns)

                # 分布统计
                stats = self.analyzer.get_distribution_stats(data[selected_numeric])

                metric_cols = st.columns(4)
                with metric_cols[0]:
                    st.metric("均值", f"{stats['mean']:.2f}")
                with metric_cols[1]:
                    st.metric("标准差", f"{stats['std']:.2f}")
                with metric_cols[2]:
                    st.metric("偏度", f"{stats['skewness']:.2f}")
                with metric_cols[3]:
                    st.metric("峰度", f"{stats['kurtosis']:.2f}")

                # 分布图
                fig_dist = self.visualizer.create_distribution_plot(data, selected_numeric)
                st.plotly_chart(fig_dist, use_container_width=True)
            else:
                st.info("ℹ️ 没有数值型列可用于分布分析")

        with col2:
            if categorical_columns:
                selected_categorical = st.selectbox("选择类别列", categorical_columns)

                # 类别分布
                value_counts = data[selected_categorical].value_counts()

                metric_cols = st.columns(3)
                with metric_cols[0]:
                    st.metric("唯一值数量", len(value_counts))
                with metric_cols[1]:
                    st.metric("最多类别", value_counts.index[0])
                with metric_cols[2]:
                    st.metric("最多频次", value_counts.iloc[0])

                # 类别分布图
                fig_cat = self.visualizer.create_categorical_plot(data, selected_categorical)
                st.plotly_chart(fig_cat, use_container_width=True)
            else:
                st.info("ℹ️ 没有类别型列可用于分布分析")

    def _render_trend_analysis(self, data):
        """渲染趋势分析"""
        st.subheader("趋势分析")

        # 自动检测日期列
        date_columns = []
        for col in data.columns:
            if data[col].dtype == 'object':
                try:
                    pd.to_datetime(data[col])
                    date_columns.append(col)
                except:
                    continue

        if date_columns:
            col1, col2, col3 = st.columns(3)

            with col1:
                date_col = st.selectbox("日期列", date_columns)
            with col2:
                value_col = st.selectbox("数值列",
                                         data.select_dtypes(include=[np.number]).columns.tolist())
            with col3:
                agg_method = st.selectbox("聚合方法", ["mean", "sum", "count", "min", "max"])

            # 趋势分析
            trend_data = self.analyzer.analyze_trends(data, date_col, value_col, agg_method)
            fig_trend = self.visualizer.create_trend_plot(trend_data, value_col, agg_method)
            st.plotly_chart(fig_trend, use_container_width=True)

            # 趋势统计
            trend_stats = self.analyzer.get_trend_statistics(trend_data, value_col)

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("趋势方向", trend_stats['direction'])
            with col2:
                st.metric("平均变化率", f"{trend_stats['avg_change_rate']:.2f}%")
            with col3:
                st.metric("波动性", f"{trend_stats['volatility']:.2f}")
            with col4:
                st.metric("季节性强度", f"{trend_stats['seasonality_strength']:.2f}")
        else:
            st.info("ℹ️ 未检测到日期列，无法进行趋势分析")

    def _render_cross_analysis(self, data):
        """渲染交叉分析"""
        st.subheader("交叉分析")

        categorical_columns = data.select_dtypes(include=['object']).columns.tolist()
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()

        if len(categorical_columns) >= 1 and len(numeric_columns) >= 1:
            col1, col2, col3 = st.columns(3)

            with col1:
                row_var = st.selectbox("行变量", categorical_columns)
            with col2:
                col_var = st.selectbox("列变量", [None] + categorical_columns)
            with col3:
                value_var = st.selectbox("数值变量", numeric_columns)
                agg_func = st.selectbox("聚合函数", ["mean", "sum", "count", "std"])

            if st.button("生成交叉表"):
                pivot_table = self.analyzer.create_cross_table(data, row_var, col_var, value_var, agg_func)
                st.dataframe(pivot_table.style.background_gradient(cmap='Blues'), use_container_width=True)

                # 交叉分析可视化
                fig_cross = self.visualizer.create_cross_analysis_plot(data, row_var, col_var, value_var, agg_func)
                st.plotly_chart(fig_cross, use_container_width=True)
        else:
            st.warning("⚠️ 需要至少1个类别型列和1个数值型列进行交叉分析")

    def render_visualization_page(self):
        """渲染数据可视化页面"""
        if st.session_state.current_data is None:
            st.warning("⚠️ 请先导入数据")
            return

        st.markdown('<div class="section-header">📈 数据可视化</div>', unsafe_allow_html=True)

        data = st.session_state.processed_data if st.session_state.processed_data is not None else st.session_state.current_data

        # 图表类型选择
        chart_types = {
            "散点图": "scatter",
            "折线图": "line",
            "柱状图": "bar",
            "箱线图": "box",
            "直方图": "histogram",
            "饼图": "pie",
            "热力图": "heatmap",
            "面积图": "area",
            " violin图": "violin"
        }

        selected_chart = st.selectbox("选择图表类型", list(chart_types.keys()))

        # 根据图表类型显示不同的配置选项
        if selected_chart == "散点图":
            self._render_scatter_plot_config(data)
        elif selected_chart == "折线图":
            self._render_line_plot_config(data)
        elif selected_chart == "柱状图":
            self._render_bar_plot_config(data)
        elif selected_chart == "箱线图":
            self._render_box_plot_config(data)
        elif selected_chart == "直方图":
            self._render_histogram_config(data)
        elif selected_chart == "饼图":
            self._render_pie_chart_config(data)
        elif selected_chart == "热力图":
            self._render_heatmap_config(data)

    def _render_scatter_plot_config(self, data):
        """渲染散点图配置"""
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            x_col = st.selectbox("X轴", data.select_dtypes(include=[np.number]).columns.tolist())
        with col2:
            y_col = st.selectbox("Y轴", data.select_dtypes(include=[np.number]).columns.tolist())
        with col3:
            color_col = st.selectbox("颜色分组", [None] + data.select_dtypes(include=['object']).columns.tolist())
        with col4:
            size_col = st.selectbox("大小变量", [None] + data.select_dtypes(include=[np.number]).columns.tolist())

        if x_col and y_col:
            fig = self.visualizer.create_scatter_plot(data, x_col, y_col, color_col, size_col)
            st.plotly_chart(fig, use_container_width=True)

    def _render_line_plot_config(self, data):
        """渲染折线图配置"""
        # 检测日期列
        date_columns = []
        for col in data.columns:
            if data[col].dtype == 'object':
                try:
                    pd.to_datetime(data[col])
                    date_columns.append(col)
                except:
                    continue

        if date_columns:
            col1, col2, col3 = st.columns(3)

            with col1:
                date_col = st.selectbox("日期列", date_columns)
            with col2:
                value_col = st.selectbox("数值列", data.select_dtypes(include=[np.number]).columns.tolist())
            with col3:
                group_col = st.selectbox("分组列", [None] + data.select_dtypes(include=['object']).columns.tolist())

            if date_col and value_col:
                fig = self.visualizer.create_line_plot(data, date_col, value_col, group_col)
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("ℹ️ 未检测到日期列，无法创建折线图")

    def _render_bar_plot_config(self, data):
        """渲染柱状图配置"""
        col1, col2, col3 = st.columns(3)

        with col1:
            x_col = st.selectbox("X轴", data.columns.tolist())
        with col2:
            y_col = st.selectbox("Y轴", data.select_dtypes(include=[np.number]).columns.tolist())
        with col3:
            color_col = st.selectbox("颜色分组", [None] + data.select_dtypes(include=['object']).columns.tolist())

        if x_col and y_col:
            fig = self.visualizer.create_bar_plot(data, x_col, y_col, color_col)
            st.plotly_chart(fig, use_container_width=True)

    def _render_box_plot_config(self, data):
        """渲染箱线图配置"""
        col1, col2 = st.columns(2)

        with col1:
            x_col = st.selectbox("分组变量", [None] + data.select_dtypes(include=['object']).columns.tolist())
        with col2:
            y_col = st.selectbox("数值变量", data.select_dtypes(include=[np.number]).columns.tolist())

        if x_col and y_col:
            fig = self.visualizer.create_box_plot(data, x_col, y_col)
            st.plotly_chart(fig, use_container_width=True)

    def _render_histogram_config(self, data):
        """渲染直方图配置"""
        col1, col2 = st.columns(2)

        with col1:
            col_to_plot = st.selectbox("选择列", data.select_dtypes(include=[np.number]).columns.tolist())
        with col2:
            bins = st.slider("分组数", 5, 100, 30)

        if col_to_plot:
            fig = self.visualizer.create_histogram(data, col_to_plot, bins)
            st.plotly_chart(fig, use_container_width=True)

    def _render_pie_chart_config(self, data):
        """渲染饼图配置"""
        col_to_plot = st.selectbox("选择列", data.select_dtypes(include=['object']).columns.tolist())

        if col_to_plot:
            fig = self.visualizer.create_pie_chart(data, col_to_plot)
            st.plotly_chart(fig, use_container_width=True)

    def _render_heatmap_config(self, data):
        """渲染热力图配置"""
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_columns) >= 2:
            selected_columns = st.multiselect("选择要分析的列", numeric_columns, default=numeric_columns[:10])

            if len(selected_columns) >= 2:
                method = st.selectbox("相关性方法", ["pearson", "spearman"])
                fig = self.visualizer.create_correlation_heatmap(data[selected_columns], method)
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("⚠️ 需要至少2个数值型列创建热力图")

    def render_ml_page(self):
        """渲染机器学习页面"""
        if st.session_state.current_data is None:
            st.warning("⚠️ 请先导入数据")
            return

        st.markdown('<div class="section-header">🤖 机器学习</div>', unsafe_allow_html=True)

        data = st.session_state.processed_data if st.session_state.processed_data is not None else st.session_state.current_data

        ml_task = st.selectbox("选择任务类型", ["预测建模", "聚类分析", "降维分析", "关联规则"])

        if ml_task == "预测建模":
            self._render_prediction_modeling(data)
        elif ml_task == "聚类分析":
            self._render_clustering_analysis(data)
        elif ml_task == "降维分析":
            self._render_dimensionality_reduction(data)
        elif ml_task == "关联规则":
            self._render_association_rules(data)

    def _render_prediction_modeling(self, data):
        """渲染预测建模 - 集成特征选择版本"""
        st.subheader("预测建模")

        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_columns) < 2:
            st.warning("⚠️ 需要至少2个数值型列进行预测建模")
            return

        col1, col2 = st.columns(2)

        with col1:
            task_type = st.selectbox("任务类型", ["回归", "分类"])
            target_column = st.selectbox("目标变量", numeric_columns)

        with col2:
            available_features = [col for col in numeric_columns if col != target_column]

            # 特征选择集成
            use_feature_selection = st.checkbox("使用特征选择", value=False,
                                                help="自动选择最重要的特征进行建模")

            if use_feature_selection:
                if st.session_state.selected_features is not None:
                    st.success(f"✅ 已使用 {len(st.session_state.selected_features)} 个选择特征")
                    feature_columns = st.multiselect(
                        "特征变量",
                        available_features,
                        default=st.session_state.selected_features
                    )
                else:
                    n_features = st.slider("选择特征数量", 1, len(available_features),
                                           min(5, len(available_features)))
                    if st.button("自动选择特征"):
                        with st.spinner("正在进行特征选择..."):
                            try:
                                selected_features, _ = self.feature_selector.comprehensive_feature_selection(
                                    data, target_column, n_features
                                )
                                st.session_state.selected_features = selected_features
                                st.success(f"✅ 已选择 {len(selected_features)} 个特征")
                                st.rerun()
                            except Exception as e:
                                st.error(f"特征选择失败: {str(e)}")

                    if st.session_state.selected_features is not None:
                        feature_columns = st.multiselect(
                            "特征变量",
                            available_features,
                            default=st.session_state.selected_features
                        )
                    else:
                        feature_columns = st.multiselect("特征变量", available_features)
            else:
                feature_columns = st.multiselect("特征变量", available_features)

            model_type = st.selectbox("模型类型", ["线性回归", "随机森林", "逻辑回归", "支持向量机"])

        if st.button("训练模型", type="primary") and feature_columns:
            with st.spinner("模型训练中..."):
                try:
                    model_results = self.ml_model.train_prediction_model(
                        data, task_type.lower(), target_column, feature_columns, model_type
                    )
                except Exception as e:
                    st.error(f"❌ 模型训练失败: {str(e)}")
                    return

            # 安全地检查结果
            if not model_results:
                st.error("❌ 模型训练失败，没有返回结果")
                return

            # 确保 metrics 字典存在且包含所有必需的键
            metrics = model_results.get('metrics', {})

            # 为回归任务设置默认指标
            if task_type == "回归":
                metrics.setdefault('rmse', 0.0)
                metrics.setdefault('r2', 0.0)
                metrics.setdefault('mae', 0.0)
                metrics.setdefault('mse', 0.0)
            else:  # 分类任务
                metrics.setdefault('accuracy', 0.0)
                metrics.setdefault('precision', 0.0)
                metrics.setdefault('recall', 0.0)
                metrics.setdefault('f1', 0.0)

            st.subheader("模型性能")

            if task_type == "回归":
                # 安全地显示回归指标
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("RMSE", f"{metrics['rmse']:.4f}")
                with col2:
                    st.metric("R²", f"{metrics['r2']:.4f}")
                with col3:
                    st.metric("MAE", f"{metrics['mae']:.4f}")
                with col4:
                    st.metric("MSE", f"{metrics['mse']:.4f}")

                # 预测 vs 实际图
                if model_results.get('y_test') is not None and model_results.get('y_pred') is not None:
                    try:
                        fig = self.visualizer.create_prediction_plot(
                            model_results['y_test'], model_results['y_pred'], 'regression'
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.warning(f"无法创建预测图: {str(e)}")

            else:  # 分类
                # 安全地显示分类指标
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("准确率", f"{metrics['accuracy']:.4f}")
                with col2:
                    st.metric("精确率", f"{metrics['precision']:.4f}")
                with col3:
                    st.metric("召回率", f"{metrics['recall']:.4f}")
                with col4:
                    st.metric("F1分数", f"{metrics['f1']:.4f}")

                # 混淆矩阵
                if model_results.get('y_test') is not None and model_results.get('y_pred') is not None:
                    try:
                        fig = self.visualizer.create_confusion_matrix(
                            model_results['y_test'], model_results['y_pred']
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.warning(f"无法创建混淆矩阵: {str(e)}")

            # 特征重要性
            feature_importance = model_results.get('feature_importance')
            if feature_importance is not None and not feature_importance.empty:
                st.subheader("特征重要性")
                try:
                    fig_importance = self.visualizer.create_feature_importance_plot(feature_importance)
                    st.plotly_chart(fig_importance, use_container_width=True)
                except Exception as e:
                    st.warning(f"无法创建特征重要性图: {str(e)}")
            else:
                st.info("ℹ️ 该模型不支持特征重要性分析")

    def _render_clustering_analysis(self, data):
        """渲染聚类分析"""
        st.subheader("聚类分析")

        col1, col2, col3 = st.columns(3)

        with col1:
            cluster_features = st.multiselect("聚类特征",
                                              data.select_dtypes(include=[np.number]).columns.tolist())
        with col2:
            n_clusters = st.slider("聚类数量", 2, 10, 3)
        with col3:
            algorithm = st.selectbox("聚类算法", ["K-Means", "DBSCAN", "层次聚类"])

        if st.button("执行聚类") and cluster_features:
            clustering_results = self.ml_model.perform_clustering(
                data, cluster_features, n_clusters, algorithm
            )

            st.success(f"✅ 聚类完成！共生成 {len(np.unique(clustering_results['labels']))} 个簇")

            if clustering_results['silhouette_score'] > -1:
                st.metric("轮廓系数", f"{clustering_results['silhouette_score']:.4f}")

            # 聚类可视化
            if len(cluster_features) >= 2:
                fig_cluster = self.visualizer.create_clustering_plot(
                    data, cluster_features, clustering_results['labels']
                )
                st.plotly_chart(fig_cluster, use_container_width=True)

            # 聚类统计
            st.subheader("各聚类中心统计")
            cluster_stats = self.ml_model.get_cluster_statistics(data, cluster_features, clustering_results['labels'])
            st.dataframe(cluster_stats, use_container_width=True)

    def _render_dimensionality_reduction(self, data):
        """渲染降维分析"""
        st.subheader("降维分析")

        col1, col2 = st.columns(2)

        with col1:
            pca_features = st.multiselect("选择特征",
                                          data.select_dtypes(include=[np.number]).columns.tolist())
        with col2:
            n_components = st.slider("主成分数量", 2, 5, 2)

        if st.button("执行PCA") and pca_features:
            pca_results = self.ml_model.perform_pca(data, pca_features, n_components)

            st.subheader("主成分解释方差")
            for i, var in enumerate(pca_results['explained_variance_ratio']):
                st.write(f"PC{i + 1}: {var:.2%}")

            st.write(f"累计解释方差: {sum(pca_results['explained_variance_ratio']):.2%}")

            # PCA可视化
            if n_components >= 2:
                fig_pca = self.visualizer.create_pca_plot(pca_results['pca_data'])
                st.plotly_chart(fig_pca, use_container_width=True)

    def _render_association_rules(self, data):
        """渲染关联规则"""
        st.subheader("关联规则分析")
        st.info("🔧 关联规则分析功能开发中...")

    def render_insights_page(self):
        """渲染智能洞察页面"""
        if st.session_state.current_data is None:
            st.warning("⚠️ 请先导入数据")
            return

        st.markdown('<div class="section-header">💡 智能洞察</div>', unsafe_allow_html=True)

        data = st.session_state.processed_data if st.session_state.processed_data is not None else st.session_state.current_data

        if st.button("🎯 生成智能分析报告", type="primary"):
            with st.spinner("正在分析数据并生成洞察..."):
                insights_report = self.insight_generator.generate_comprehensive_insights(data)

            self._display_insights_report(insights_report)

        # 特定分析工具
        st.subheader("分析工具")
        col1, col2 = st.columns(2)

        with col1:
            if st.button("🔍 异常检测分析"):
                self._run_anomaly_detection(data)

        with col2:
            if st.button("📈 趋势模式识别"):
                self._run_trend_analysis(data)

    def _display_insights_report(self, report):
        """显示洞察报告"""
        st.subheader("📊 分析报告概览")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("生成时间", report['timestamp'])
        with col2:
            st.metric("数据规模", f"{report['dataset_shape'][0]} × {report['dataset_shape'][1]}")
        with col3:
            missing_percentage = report['missing_percentage']
            st.metric("数据完整性", f"{(100 - missing_percentage):.1f}%")

        # 关键洞察
        if report['key_insights']:
            st.subheader("💡 关键洞察")
            for insight in report['key_insights']:
                st.success(insight)

        # 数据质量问题
        if report['data_quality_issues']:
            st.subheader("⚠️ 数据质量问题")
            for issue in report['data_quality_issues']:
                st.warning(issue)

        # 优化建议
        if report['recommendations']:
            st.subheader("🎯 优化建议")
            for recommendation in report['recommendations']:
                st.info(recommendation)

        # 下载报告
        report_text = self.insight_generator.generate_report_text(report)
        st.download_button(
            "📥 下载完整报告",
            report_text,
            "data_analysis_report.txt",
            "text/plain"
        )

    def _run_anomaly_detection(self, data):
        """运行异常检测"""
        st.subheader("异常检测分析")

        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()

        if numeric_columns:
            selected_column = st.selectbox("选择分析列", numeric_columns)

            anomalies = self.insight_generator.detect_anomalies(data, selected_column)

            if not anomalies.empty:
                st.write(f"检测到 {len(anomalies)} 个异常值")

                col1, col2 = st.columns(2)

                with col1:
                    st.dataframe(anomalies.head(10), use_container_width=True)

                with col2:
                    fig_anomaly = self.visualizer.create_anomaly_detection_plot(data, selected_column, anomalies)
                    st.plotly_chart(fig_anomaly, use_container_width=True)
            else:
                st.success("✅ 未检测到异常值")
        else:
            st.warning("⚠️ 没有数值型列可用于异常检测")

    def _run_trend_analysis(self, data):
        """运行趋势分析"""
        st.subheader("趋势模式识别")

        # 自动检测时间序列数据
        date_columns = []
        for col in data.columns:
            if data[col].dtype == 'object':
                try:
                    pd.to_datetime(data[col])
                    date_columns.append(col)
                except:
                    continue

        if date_columns and len(data.select_dtypes(include=[np.number]).columns) > 0:
            col1, col2 = st.columns(2)

            with col1:
                date_col = st.selectbox("时间列", date_columns)
            with col2:
                value_col = st.selectbox("数值列", data.select_dtypes(include=[np.number]).columns.tolist())

            trend_analysis = self.insight_generator.analyze_trend_patterns(data, date_col, value_col)

            if trend_analysis:
                st.write(f"**趋势方向**: {trend_analysis['direction']}")
                st.write(f"**趋势强度**: {trend_analysis['strength']}")
                st.write(f"**R²**: {trend_analysis['r_squared']:.4f}")

                fig_trend = self.visualizer.create_trend_analysis_plot(data, date_col, value_col, trend_analysis)
                st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.warning("⚠️ 需要时间序列数据进行趋势分析")

    def render_about_page(self):
        """渲染关于页面"""
        st.markdown('<div class="section-header">ℹ️ 关于智能数据分析平台</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("""
            ### 平台介绍

            **智能数据分析与可视化平台**是一个功能全面的数据分析工具，集成了数据导入、预处理、
            探索性分析、可视化展示、机器学习建模和智能洞察等核心功能。

            ### 主要特色

            - 📊 **全面的数据分析**: 从数据导入到智能洞察的全流程分析
            - 🤖 **机器学习集成**: 回归、分类、聚类、降维等机器学习算法
            - 🎯 **智能特征选择**: 自动选择最重要特征，提升模型性能
            - 📈 **丰富的可视化**: 多种交互式图表，支持自定义配置
            - 💡 **智能洞察**: 自动生成数据洞察和优化建议
            - 🎯 **用户友好**: 直观的界面设计，无需编程经验

            ### 技术栈

            - **后端**: Python, Pandas, NumPy, Scikit-learn
            - **可视化**: Plotly, Matplotlib, Seaborn
            - **界面**: Streamlit
            - **部署**: 支持本地部署和Web访问
            """)

        with col2:
            st.markdown("""
            ### 版本信息

            - **当前版本**: v2.0
            - **更新内容**: 集成特征选择功能
            - **Python版本**: 3.8+

            ### 适用场景

            - 业务数据分析
            - 科研数据处理
            - 教学演示
            - 个人项目分析
            """)

        st.markdown("---")
        st.info("""
        **注意**: 这是一个教育用途的数据分析工具。对于生产环境使用，建议进行更严格的测试和优化。
        平台仍在持续开发中，欢迎反馈和建议！
        """)

    def run(self):
        """运行平台"""
        self.setup_page()
        selected_page = self.render_sidebar()

        # 检查是否显示特征选择页面
        if hasattr(st.session_state, 'show_feature_selection') and st.session_state.show_feature_selection:
            if st.session_state.current_data is not None:
                self.render_data_preprocessing_page()
                st.session_state.show_feature_selection = False
            else:
                st.warning("请先导入数据")
                self.render_data_import_page()
        else:
            # 根据选择渲染对应页面
            if selected_page == "数据导入":
                self.render_data_import_page()
            elif selected_page == "数据概览":
                self.render_data_overview_page()
            elif selected_page == "数据预处理":
                self.render_data_preprocessing_page()
            elif selected_page == "探索性分析":
                self.render_eda_page()
            elif selected_page == "数据可视化":
                self.render_visualization_page()
            elif selected_page == "机器学习":
                self.render_ml_page()
            elif selected_page == "智能洞察":
                self.render_insights_page()
            elif selected_page == "关于":
                self.render_about_page()


def main():
    """主函数"""
    platform = DataAnalysisPlatform()
    platform.run()


if __name__ == "__main__":
    main()