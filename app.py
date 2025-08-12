import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from streamlit_option_menu import option_menu
import pandas as pd
from scipy import signal
import sympy as sp
from sympy import symbols, latex, I, exp, pi, sqrt, sin, cos
import math

# 页面配置
st.set_page_config(
    page_title="802.11a WiFi信号处理教学平台",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #667eea;
        border-bottom: 2px solid #667eea;
        padding-bottom: 0.5rem;
        margin: 1rem 0;
    }
    
    .formula-box {
        background-color: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.5rem;
    }
    
    .parameter-info {
        background-color: #e3f2fd;
        padding: 0.8rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# 802.11a参数配置类
class WiFi802_11a:
    def __init__(self):
        # 基本参数
        self.N_FFT = 64  # FFT点数
        self.N_CP = 16   # 循环前缀长度
        self.N_data = 48  # 数据子载波数
        self.N_pilot = 4  # 导频子载波数
        self.sample_rate = 20e6  # 采样率 20MHz
        
        # 子载波索引
        self.data_indices = np.array([-26, -25, -24, -23, -22, -20, -19, -18, -17, -16, -15, -14, -13, -12, -11, -10, -9, -8, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26])
        self.pilot_indices = np.array([-21, -7, 7, 21])
        self.pilot_values = np.array([1, 1, 1, -1])  # 导频值
        
        # 调制参数
        self.modulation_schemes = {
            'BPSK': {'bits_per_symbol': 1, 'constellation': np.array([1+0j, -1+0j])},
            'QPSK': {'bits_per_symbol': 2, 'constellation': np.array([1+1j, -1+1j, 1-1j, -1-1j])/np.sqrt(2)},
            '16QAM': {'bits_per_symbol': 4, 'constellation': self._generate_16qam()},
            '64QAM': {'bits_per_symbol': 6, 'constellation': self._generate_64qam()}
        }
    
    def _generate_16qam(self):
        """生成16QAM星座图"""
        constellation = []
        for i in [-3, -1, 1, 3]:
            for q in [-3, -1, 1, 3]:
                constellation.append(complex(i, q))
        return np.array(constellation) / np.sqrt(10)
    
    def _generate_64qam(self):
        """生成64QAM星座图"""
        constellation = []
        for i in [-7, -5, -3, -1, 1, 3, 5, 7]:
            for q in [-7, -5, -3, -1, 1, 3, 5, 7]:
                constellation.append(complex(i, q))
        return np.array(constellation) / np.sqrt(42)
    
    def generate_random_bits(self, n_bits):
        """生成随机比特序列"""
        return np.random.randint(0, 2, n_bits)
    
    def modulate_data(self, bits, modulation='QPSK'):
        """数据调制"""
        mod_params = self.modulation_schemes[modulation]
        bits_per_symbol = mod_params['bits_per_symbol']
        constellation = mod_params['constellation']
        
        # 将比特转换为符号索引
        n_symbols = len(bits) // bits_per_symbol
        symbols = np.zeros(n_symbols, dtype=complex)
        
        for i in range(n_symbols):
            bit_chunk = bits[i*bits_per_symbol:(i+1)*bits_per_symbol]
            symbol_index = int(''.join(map(str, bit_chunk)), 2)
            symbols[i] = constellation[symbol_index]
        
        return symbols
    
    def create_ofdm_symbol(self, data_symbols, add_pilots=True):
        """创建OFDM符号"""
        # 初始化频域符号
        freq_domain = np.zeros(self.N_FFT, dtype=complex)
        
        # 添加数据子载波
        for i, idx in enumerate(self.data_indices):
            if i < len(data_symbols):
                freq_domain[idx + self.N_FFT//2] = data_symbols[i]
        
        # 添加导频子载波
        if add_pilots:
            for i, idx in enumerate(self.pilot_indices):
                freq_domain[idx + self.N_FFT//2] = self.pilot_values[i]
        
        return freq_domain
    
    def ifft_and_add_cp(self, freq_domain):
        """IFFT变换并添加循环前缀"""
        # IFFT变换
        time_domain = np.fft.ifft(np.fft.ifftshift(freq_domain))
        
        # 添加循环前缀
        cp_symbol = np.concatenate([time_domain[-self.N_CP:], time_domain])
        
        return time_domain, cp_symbol
    
    def generate_stf(self):
        """生成短训练序列(STF)"""
        # STF频域序列 (IEEE 802.11a标准)
        stf_freq = np.zeros(64, dtype=complex)
        stf_values = np.sqrt(13/6) * np.array([0, 0, 1+1j, 0, 0, 0, -1-1j, 0, 0, 0, 1+1j, 0, 0, 0, -1-1j, 0, 0, 0, -1-1j, 0, 0, 0, 1+1j, 0, 0, 0, 0, 0, 0, 0, -1-1j, 0, 0, 0, -1-1j, 0, 0, 0, 1+1j, 0, 0, 0, 1+1j, 0, 0, 0, 1+1j, 0, 0, 0, 1+1j, 0, 0])
        
        for i in range(len(stf_values)):
            stf_freq[i] = stf_values[i]
        
        # IFFT变换
        stf_time = np.fft.ifft(np.fft.ifftshift(stf_freq))
        
        # 重复10次，总长度160个采样点
        stf_complete = np.tile(stf_time[:16], 10)
        
        return stf_freq, stf_time, stf_complete
    
    def generate_ltf(self):
        """生成长训练序列(LTF)"""
        # LTF频域序列 (IEEE 802.11a标准)
        ltf_freq = np.zeros(64, dtype=complex)
        ltf_values = np.array([0, 1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1])
        
        for i in range(len(ltf_values)):
            ltf_freq[i] = ltf_values[i]
        
        # IFFT变换
        ltf_time = np.fft.ifft(np.fft.ifftshift(ltf_freq))
        
        # 添加循环前缀，总长度80个采样点 (32 + 64)
        ltf_with_cp = np.concatenate([ltf_time[-32:], ltf_time, ltf_time])
        
        return ltf_freq, ltf_time, ltf_with_cp

# 初始化WiFi对象
wifi = WiFi802_11a()

# 全局WiFi标准选择器
st.sidebar.markdown("### 🌐 WiFi标准选择")
wifi_standard = st.sidebar.selectbox(
    "选择WiFi标准",
    ["802.11a", "802.11b", "802.11n", "802.11ax"],
    index=0,
    help="选择的标准将影响所有页面的显示内容"
)

# 根据选择的标准定义帧结构
if wifi_standard == "802.11a":
    frame_segments = [
        {'name': 'STF', 'start': 0, 'end': 8, 'color': 'royalblue', 'description': 'Short Training Field'},
        {'name': 'LTF', 'start': 8, 'end': 16, 'color': 'mediumseagreen', 'description': 'Long Training Field'},
        {'name': 'L_SIG', 'start': 16, 'end': 20, 'color': 'gold', 'description': 'Legacy Signal Field'},
        {'name': 'DATA', 'start': 20, 'end': 36, 'color': 'lightcoral', 'description': 'Data Field'}
    ]
    bandwidth = "20 MHz"
    subcarriers = 64
    max_rate = "54 Mbps"
    
elif wifi_standard == "802.11b":
    frame_segments = [
        {'name': 'SYNC', 'start': 0, 'end': 128, 'color': 'royalblue', 'description': 'Synchronization'},
        {'name': 'SFD', 'start': 128, 'end': 144, 'color': 'mediumseagreen', 'description': 'Start Frame Delimiter'},
        {'name': 'PLCP', 'start': 144, 'end': 192, 'color': 'gold', 'description': 'PLCP Header'},
        {'name': 'PSDU', 'start': 192, 'end': 400, 'color': 'lightcoral', 'description': 'PLCP Service Data Unit'}
    ]
    bandwidth = "22 MHz"
    subcarriers = 1  # 单载波
    max_rate = "11 Mbps"
    
elif wifi_standard == "802.11n":
    frame_segments = [
        {'name': 'L_STF', 'start': 0, 'end': 8, 'color': 'royalblue', 'description': 'Legacy Short Training Field'},
        {'name': 'L_LTF', 'start': 8, 'end': 16, 'color': 'mediumseagreen', 'description': 'Legacy Long Training Field'},
        {'name': 'L_SIG', 'start': 16, 'end': 20, 'color': 'gold', 'description': 'Legacy Signal Field'},
        {'name': 'HT_SIG', 'start': 20, 'end': 28, 'color': 'orange', 'description': 'HT Signal Field'},
        {'name': 'HT_STF', 'start': 28, 'end': 32, 'color': 'purple', 'description': 'HT Short Training Field'},
        {'name': 'HT_LTF', 'start': 32, 'end': 36, 'color': 'darkgreen', 'description': 'HT Long Training Field'},
        {'name': 'DATA', 'start': 36, 'end': 52, 'color': 'lightcoral', 'description': 'Data Field'}
    ]
    bandwidth = "20/40 MHz"
    subcarriers = 64  # 20MHz模式
    max_rate = "600 Mbps"
    
elif wifi_standard == "802.11ax":
    frame_segments = [
        {'name': 'L_STF', 'start': 0, 'end': 8, 'color': 'royalblue', 'description': 'Legacy Short Training Field'},
        {'name': 'L_LTF', 'start': 8, 'end': 16, 'color': 'mediumseagreen', 'description': 'Legacy Long Training Field'},
        {'name': 'L_SIG', 'start': 16, 'end': 20, 'color': 'gold', 'description': 'Legacy Signal Field'},
        {'name': 'RL_SIG', 'start': 20, 'end': 24, 'color': 'goldenrod', 'description': 'Repeated Legacy Signal'},
        {'name': 'HE_SIG_A', 'start': 24, 'end': 32, 'color': 'orange', 'description': 'HE Signal Field A'},
        {'name': 'HE_SIG_B', 'start': 32, 'end': 36, 'color': 'darkorange', 'description': 'HE Signal Field B'},
        {'name': 'HE_STF', 'start': 36, 'end': 40, 'color': 'purple', 'description': 'HE Short Training Field'},
        {'name': 'HE_LTF', 'start': 40, 'end': 44, 'color': 'darkgreen', 'description': 'HE Long Training Field'},
        {'name': 'DATA', 'start': 44, 'end': 60, 'color': 'lightcoral', 'description': 'Data Field'}
    ]
    bandwidth = "20/40/80/160 MHz"
    subcarriers = 256  # 20MHz模式
    max_rate = "9.6 Gbps"

# 主标题 - 动态显示选择的标准
st.markdown(f'<h1 class="main-header">📡 {wifi_standard} WiFi信号处理教学平台</h1>', unsafe_allow_html=True)

# 侧边栏菜单
with st.sidebar:
    selected = option_menu(
        "信号处理流程",
        ["概览", "比特编码", "IQ调制", "OFDM调制", "STF序列", "LTF序列", "完整帧结构", "多标准对比", "HDL框图设计", "完整链路动画", "网站发布"],
        icons=['house', 'binary', 'diagram-2', 'grid', 'signal', 'broadcast', 'collection', 'layers', 'cpu', 'play-circle', 'cloud'],
        menu_icon="cast",
        default_index=0,
        styles={
            "container": {"padding": "0!important", "background-color": "#fafafa"},
            "icon": {"color": "#667eea", "font-size": "18px"}, 
            "nav-link": {"font-size": "16px", "text-align": "left", "margin":"0px", "--hover-color": "#eee"},
            "nav-link-selected": {"background-color": "#667eea"},
        }
    )

# 参数设置区域
st.sidebar.markdown("### 🎛️ 参数设置")

# 调制方式选择
modulation = st.sidebar.selectbox(
    "调制方式",
    ['BPSK', 'QPSK', '16QAM', '64QAM'],
    index=1
)

# 数据长度设置
n_data_symbols = st.sidebar.slider("数据符号数", 1, 48, 24)
n_bits = n_data_symbols * wifi.modulation_schemes[modulation]['bits_per_symbol']

# 预设参数
st.sidebar.markdown("### 📋 预设参数")
preset = st.sidebar.selectbox(
    "选择预设",
    ["自定义", "基础QPSK", "高速64QAM", "抗干扰BPSK", "平衡16QAM"]
)

if preset == "基础QPSK":
    modulation = "QPSK"
    n_data_symbols = 24
elif preset == "高速64QAM":
    modulation = "64QAM"
    n_data_symbols = 48
elif preset == "抗干扰BPSK":
    modulation = "BPSK"
    n_data_symbols = 12
elif preset == "平衡16QAM":
    modulation = "16QAM"
    n_data_symbols = 36

# 生成信号数据
@st.cache_data
def generate_signal_data(modulation, n_data_symbols):
    # 生成随机比特
    n_bits = n_data_symbols * wifi.modulation_schemes[modulation]['bits_per_symbol']
    bits = wifi.generate_random_bits(n_bits)
    
    # 调制
    data_symbols = wifi.modulate_data(bits, modulation)
    
    # 创建OFDM符号
    freq_domain = wifi.create_ofdm_symbol(data_symbols[:n_data_symbols])
    
    # IFFT和循环前缀
    time_domain, cp_symbol = wifi.ifft_and_add_cp(freq_domain)
    
    # 生成训练序列
    stf_freq, stf_time, stf_complete = wifi.generate_stf()
    ltf_freq, ltf_time, ltf_complete = wifi.generate_ltf()
    
    return {
        'bits': bits,
        'data_symbols': data_symbols,
        'freq_domain': freq_domain,
        'time_domain': time_domain,
        'cp_symbol': cp_symbol,
        'stf_freq': stf_freq,
        'stf_time': stf_time,
        'stf_complete': stf_complete,
        'ltf_freq': ltf_freq,
        'ltf_time': ltf_time,
        'ltf_complete': ltf_complete
    }

# 生成当前信号数据
signal_data = generate_signal_data(modulation, n_data_symbols)

# 根据选择的页面显示内容
if selected == "概览":
    st.markdown('<div class="section-header">📊 802.11a信号处理流程概览</div>', unsafe_allow_html=True)
    
    # 流程图
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # 创建流程图
        fig = go.Figure()
        
        # 定义流程步骤
        steps = [
            "随机比特生成",
            "信道编码",
            f"{modulation}调制",
            "OFDM调制",
            "添加训练序列",
            "射频发射"
        ]
        
        # 创建流程框图
        for i, step in enumerate(steps):
            fig.add_shape(
                type="rect",
                x0=i*1.5, y0=0, x1=i*1.5+1, y1=0.5,
                line=dict(color="RoyalBlue", width=2),
                fillcolor="LightBlue"
            )
            fig.add_annotation(
                x=i*1.5+0.5, y=0.25,
                text=step,
                showarrow=False,
                font=dict(size=10)
            )
            
            if i < len(steps)-1:
                fig.add_annotation(
                    x=i*1.5+1.25, y=0.25,
                    text="→",
                    showarrow=False,
                    font=dict(size=16, color="red")
                )
        
        fig.update_layout(
            title="802.11a信号处理流程",
            xaxis=dict(range=[-0.5, len(steps)*1.5], showgrid=False, showticklabels=False),
            yaxis=dict(range=[-0.2, 0.7], showgrid=False, showticklabels=False),
            height=200,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 当前参数")
        st.markdown(f"""
        <div class="parameter-info">
        <strong>调制方式:</strong> {modulation}<br>
        <strong>数据符号数:</strong> {n_data_symbols}<br>
        <strong>比特数:</strong> {n_bits}<br>
        <strong>FFT点数:</strong> {wifi.N_FFT}<br>
        <strong>循环前缀:</strong> {wifi.N_CP}<br>
        <strong>采样率:</strong> 20 MHz
        </div>
        """, unsafe_allow_html=True)
    
    # 关键公式展示
    st.markdown("### 📝 核心公式")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="formula-box">
        <h4>OFDM调制公式</h4>
        <p>时域信号:</p>
        $$x(t) = \\sum_{k=0}^{N-1} X_k e^{j2\\pi k \\Delta f t}$$
        <p>其中：</p>
        <ul>
        <li>$X_k$: 第k个子载波的复数符号</li>
        <li>$\\Delta f$: 子载波间隔 (312.5 kHz)</li>
        <li>$N$: 子载波总数 (64)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="formula-box">
        <h4>循环前缀</h4>
        <p>添加循环前缀的符号:</p>
        $$s_{CP}[n] = \\begin{cases} 
        s[n+N] & \\text{if } -N_{CP} \\leq n < 0 \\\\
        s[n] & \\text{if } 0 \\leq n < N
        \\end{cases}$$
        <p>其中：</p>
        <ul>
        <li>$N_{CP}$: 循环前缀长度 (16)</li>
        <li>$N$: OFDM符号长度 (64)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

elif selected == "比特编码":
    st.markdown('<div class="section-header">🔢 比特编码与映射</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        # 比特序列可视化
        bits_display = signal_data['bits'][:min(64, len(signal_data['bits']))]  # 只显示前64位
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=np.arange(len(bits_display)),
            y=bits_display,
            mode='markers+lines',
            line=dict(shape='hv', width=3, color='blue'),
            marker=dict(size=8, color='red'),
            name='比特序列'
        ))
        
        fig.update_layout(
            title=f"随机比特序列 (显示前{len(bits_display)}位)",
            xaxis_title="比特索引",
            yaxis_title="比特值",
            yaxis=dict(tickmode='array', tickvals=[0, 1]),
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 比特统计")
        ones = np.sum(signal_data['bits'])
        zeros = len(signal_data['bits']) - ones
        
        fig_pie = go.Figure(data=[go.Pie(
            labels=['0', '1'],
            values=[zeros, ones],
            hole=0.3,
            marker_colors=['lightcoral', 'lightblue']
        )])
        fig_pie.update_layout(title="比特分布", height=300)
        st.plotly_chart(fig_pie, use_container_width=True)
        
        st.markdown(f"""
        **总比特数:** {len(signal_data['bits'])}  
        **'1'的数量:** {ones}  
        **'0'的数量:** {zeros}  
        **比例:** {ones/len(signal_data['bits']):.2%} / {zeros/len(signal_data['bits']):.2%}
        """)
    
    # 编码原理
    st.markdown("### 📚 编码原理")
    st.markdown("""
    <div class="formula-box">
    <h4>比特到符号的映射</h4>
    <p>对于不同的调制方式，比特到符号的映射规则如下：</p>
    <ul>
    <li><strong>BPSK:</strong> 1 bit → 1 symbol (0→-1, 1→+1)</li>
    <li><strong>QPSK:</strong> 2 bits → 1 symbol (00→-1-j, 01→-1+j, 10→+1-j, 11→+1+j)</li>
    <li><strong>16QAM:</strong> 4 bits → 1 symbol (16种组合)</li>
    <li><strong>64QAM:</strong> 6 bits → 1 symbol (64种组合)</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

elif selected == "IQ调制":
    st.markdown('<div class="section-header">🌟 IQ调制与星座图</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # 星座图
        constellation = wifi.modulation_schemes[modulation]['constellation']
        data_symbols = signal_data['data_symbols']
        
        fig = go.Figure()
        
        # 标准星座点
        fig.add_trace(go.Scatter(
            x=constellation.real,
            y=constellation.imag,
            mode='markers',
            marker=dict(size=15, color='red', symbol='x', line=dict(width=2)),
            name=f'{modulation}标准星座点'
        ))
        
        # 实际数据点
        fig.add_trace(go.Scatter(
            x=data_symbols.real,
            y=data_symbols.imag,
            mode='markers',
            marker=dict(size=8, color='blue', opacity=0.6),
            name='数据符号'
        ))
        
        fig.update_layout(
            title=f"{modulation} 星座图",
            xaxis_title="同相分量 (I)",
            yaxis_title="正交分量 (Q)",
            xaxis=dict(scaleanchor="y", scaleratio=1),
            yaxis=dict(scaleanchor="x", scaleratio=1),
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # 3D星座图
        fig_3d = go.Figure()
        
        # 添加符号索引作为Z轴
        symbol_indices = np.arange(len(data_symbols))
        
        fig_3d.add_trace(go.Scatter3d(
            x=data_symbols.real,
            y=data_symbols.imag,
            z=symbol_indices,
            mode='markers+lines',
            marker=dict(size=6, color=symbol_indices, colorscale='Viridis'),
            line=dict(width=3, color='gray'),
            name='符号序列'
        ))
        
        fig_3d.update_layout(
            title="3D符号序列",
            scene=dict(
                xaxis_title="I分量",
                yaxis_title="Q分量",
                zaxis_title="符号索引"
            ),
            height=500
        )
        
        st.plotly_chart(fig_3d, use_container_width=True)
    
    # IQ分量时域波形
    st.markdown("### 📈 IQ分量时域波形")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_i = go.Figure()
        fig_i.add_trace(go.Scatter(
            x=np.arange(len(data_symbols)),
            y=data_symbols.real,
            mode='markers+lines',
            name='I分量',
            line=dict(color='blue')
        ))
        fig_i.update_layout(title="同相分量 (I)", xaxis_title="符号索引", yaxis_title="幅度")
        st.plotly_chart(fig_i, use_container_width=True)
    
    with col2:
        fig_q = go.Figure()
        fig_q.add_trace(go.Scatter(
            x=np.arange(len(data_symbols)),
            y=data_symbols.imag,
            mode='markers+lines',
            name='Q分量',
            line=dict(color='red')
        ))
        fig_q.update_layout(title="正交分量 (Q)", xaxis_title="符号索引", yaxis_title="幅度")
        st.plotly_chart(fig_q, use_container_width=True)

elif selected == "OFDM调制":
    st.markdown('<div class="section-header">🔄 OFDM调制与子载波分配</div>', unsafe_allow_html=True)
    
    # 频域子载波分配
    col1, col2 = st.columns([3, 2])
    
    with col1:
        freq_domain = signal_data['freq_domain']
        subcarrier_indices = np.arange(-32, 32)
        
        fig = go.Figure()
        
        # 数据子载波
        data_mask = np.zeros(64, dtype=bool)
        for idx in wifi.data_indices:
            data_mask[idx + 32] = True
        
        fig.add_trace(go.Scatter(
            x=subcarrier_indices[data_mask],
            y=np.abs(freq_domain[data_mask]),
            mode='markers',
            marker=dict(size=8, color='blue'),
            name='数据子载波'
        ))
        
        # 导频子载波
        pilot_mask = np.zeros(64, dtype=bool)
        for idx in wifi.pilot_indices:
            pilot_mask[idx + 32] = True
        
        fig.add_trace(go.Scatter(
            x=subcarrier_indices[pilot_mask],
            y=np.abs(freq_domain[pilot_mask]),
            mode='markers',
            marker=dict(size=12, color='red', symbol='diamond'),
            name='导频子载波'
        ))
        
        # 零子载波
        zero_mask = ~(data_mask | pilot_mask)
        fig.add_trace(go.Scatter(
            x=subcarrier_indices[zero_mask],
            y=np.abs(freq_domain[zero_mask]),
            mode='markers',
            marker=dict(size=6, color='gray'),
            name='零子载波'
        ))
        
        fig.update_layout(
            title="OFDM子载波分配 (频域)",
            xaxis_title="子载波索引",
            yaxis_title="幅度",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📋 子载波信息")
        st.markdown(f"""
        **总子载波数:** 64  
        **数据子载波:** 48  
        **导频子载波:** 4  
        **零子载波:** 12  
        **当前使用数据子载波:** {n_data_symbols}
        """)
        
        # 子载波功率分布饼图
        fig_pie = go.Figure(data=[go.Pie(
            labels=['数据', '导频', '零载波'],
            values=[48, 4, 12],
            hole=0.3,
            marker_colors=['lightblue', 'lightcoral', 'lightgray']
        )])
        fig_pie.update_layout(title="子载波分布", height=300)
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # 3D频域可视化
    st.markdown("### 🌊 3D频域可视化")
    
    # 创建3D频域图
    freq_indices = np.arange(64)
    freq_real = freq_domain.real
    freq_imag = freq_domain.imag
    freq_mag = np.abs(freq_domain)
    
    fig_3d = go.Figure()
    
    fig_3d.add_trace(go.Scatter3d(
        x=freq_indices,
        y=freq_real,
        z=freq_imag,
        mode='markers+lines',
        marker=dict(
            size=5,
            color=freq_mag,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="幅度")
        ),
        line=dict(width=3, color='gray'),
        name='频域符号'
    ))
    
    fig_3d.update_layout(
        title="3D频域表示 (实部-虚部-子载波索引)",
        scene=dict(
            xaxis_title="子载波索引",
            yaxis_title="实部",
            zaxis_title="虚部"
        ),
        height=600
    )
    
    st.plotly_chart(fig_3d, use_container_width=True)
    
    # 时域OFDM符号
    col1, col2 = st.columns(2)
    
    with col1:
        time_domain = signal_data['time_domain']
        
        fig_time = go.Figure()
        fig_time.add_trace(go.Scatter(
            x=np.arange(len(time_domain)),
            y=time_domain.real,
            name='实部',
            line=dict(color='blue')
        ))
        fig_time.add_trace(go.Scatter(
            x=np.arange(len(time_domain)),
            y=time_domain.imag,
            name='虚部',
            line=dict(color='red')
        ))
        
        fig_time.update_layout(
            title="OFDM时域符号 (IFFT后)",
            xaxis_title="采样点",
            yaxis_title="幅度"
        )
        
        st.plotly_chart(fig_time, use_container_width=True)
    
    with col2:
        cp_symbol = signal_data['cp_symbol']
        
        fig_cp = go.Figure()
        fig_cp.add_trace(go.Scatter(
            x=np.arange(len(cp_symbol)),
            y=np.abs(cp_symbol),
            name='包络',
            fill='tonexty',
            line=dict(color='purple')
        ))
        
        # 标记循环前缀区域
        fig_cp.add_vrect(
            x0=0, x1=wifi.N_CP,
            fillcolor="red", opacity=0.2,
            annotation_text="循环前缀", annotation_position="top left"
        )
        
        fig_cp.update_layout(
            title="添加循环前缀后的符号",
            xaxis_title="采样点",
            yaxis_title="幅度"
        )
        
        st.plotly_chart(fig_cp, use_container_width=True)

elif selected == "STF序列":
    st.markdown('<div class="section-header">📶 短训练序列 (STF)</div>', unsafe_allow_html=True)
    
    stf_freq = signal_data['stf_freq']
    stf_time = signal_data['stf_time']
    stf_complete = signal_data['stf_complete']
    
    # 可点击的时频域切换
    view_mode = st.radio("选择视图", ["时域", "频域", "时频联合"], horizontal=True)
    
    if view_mode == "时域":
        col1, col2 = st.columns([3, 1])
        
        with col1:
            fig = go.Figure()
            
            # 完整STF序列
            time_axis = np.arange(len(stf_complete)) / wifi.sample_rate * 1e6  # 转换为微秒
            
            fig.add_trace(go.Scatter(
                x=time_axis,
                y=stf_complete.real,
                name='STF实部',
                line=dict(color='blue', width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=time_axis,
                y=stf_complete.imag,
                name='STF虚部',
                line=dict(color='red', width=2)
            ))
            
            # 标记重复周期
            for i in range(1, 10):
                fig.add_vline(x=i*0.8, line_dash="dash", line_color="gray", opacity=0.5)
            
            fig.update_layout(
                title="STF时域波形 (10个重复周期)",
                xaxis_title="时间 (μs)",
                yaxis_title="幅度",
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 📊 STF参数")
            st.markdown(f"""
            **序列长度:** 160 samples  
            **重复周期:** 16 samples  
            **重复次数:** 10  
            **持续时间:** 8 μs  
            **功能:** 自动增益控制、粗同步
            """)
    
    elif view_mode == "频域":
        col1, col2 = st.columns(2)
        
        with col1:
            # STF频域特性
            fig = go.Figure()
            
            subcarrier_indices = np.arange(-32, 32)
            stf_mag = np.abs(np.fft.fftshift(stf_freq))
            
            fig.add_trace(go.Scatter(
                x=subcarrier_indices,
                y=stf_mag,
                mode='markers+lines',
                marker=dict(size=8, color='green'),
                name='STF频域幅度'
            ))
            
            fig.update_layout(
                title="STF频域特性",
                xaxis_title="子载波索引",
                yaxis_title="幅度",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # STF相位特性
            fig_phase = go.Figure()
            
            stf_phase = np.angle(np.fft.fftshift(stf_freq))
            
            fig_phase.add_trace(go.Scatter(
                x=subcarrier_indices,
                y=stf_phase,
                mode='markers+lines',
                marker=dict(size=8, color='orange'),
                name='STF相位'
            ))
            
            fig_phase.update_layout(
                title="STF相位特性",
                xaxis_title="子载波索引",
                yaxis_title="相位 (弧度)",
                height=400
            )
            
            st.plotly_chart(fig_phase, use_container_width=True)
    
    else:  # 时频联合
        # 3D时频图
        fig_3d = go.Figure()
        
        # 计算短时傅里叶变换
        f, t, Zxx = signal.stft(stf_complete, wifi.sample_rate, nperseg=32, noverlap=16)
        
        fig_3d.add_trace(go.Surface(
            x=t*1e6,  # 转换为微秒
            y=f/1e6,  # 转换为MHz
            z=20*np.log10(np.abs(Zxx) + 1e-10),  # dB
            colorscale='Viridis',
            name='STF时频图'
        ))
        
        fig_3d.update_layout(
            title="STF 3D时频分析",
            scene=dict(
                xaxis_title="时间 (μs)",
                yaxis_title="频率 (MHz)",
                zaxis_title="功率 (dB)"
            ),
            height=600
        )
        
        st.plotly_chart(fig_3d, use_container_width=True)
    
    # STF原理说明
    st.markdown("### 📚 STF原理")
    st.markdown("""
    <div class="formula-box">
    <h4>短训练序列的作用</h4>
    <ul>
    <li><strong>自动增益控制 (AGC):</strong> 调整接收机增益</li>
    <li><strong>粗时间同步:</strong> 检测帧的开始</li>
    <li><strong>粗频率同步:</strong> 初步频率偏移估计</li>
    <li><strong>信道估计:</strong> 初步信道特性评估</li>
    </ul>
    
    <h4>STF序列特点</h4>
    <p>STF序列具有良好的自相关特性，重复结构便于同步检测：</p>
    $$R_{STF}(\\tau) = \\sum_{n=0}^{N-1} s_{STF}[n] \\cdot s_{STF}^*[n-\\tau]$$
    </div>
    """, unsafe_allow_html=True)

elif selected == "LTF序列":
    st.markdown('<div class="section-header">📡 长训练序列 (LTF)</div>', unsafe_allow_html=True)
    
    ltf_freq = signal_data['ltf_freq']
    ltf_time = signal_data['ltf_time']
    ltf_complete = signal_data['ltf_complete']
    
    # 可点击的视图选择
    view_mode = st.radio("选择视图", ["时域分析", "频域分析", "信道估计"], horizontal=True)
    
    if view_mode == "时域分析":
        col1, col2 = st.columns([3, 1])
        
        with col1:
            fig = go.Figure()
            
            time_axis = np.arange(len(ltf_complete)) / wifi.sample_rate * 1e6
            
            fig.add_trace(go.Scatter(
                x=time_axis,
                y=ltf_complete.real,
                name='LTF实部',
                line=dict(color='blue', width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=time_axis,
                y=ltf_complete.imag,
                name='LTF虚部',
                line=dict(color='red', width=2)
            ))
            
            # 标记循环前缀和两个LTF符号
            fig.add_vrect(x0=0, x1=1.6, fillcolor="yellow", opacity=0.3, annotation_text="CP")
            fig.add_vrect(x0=1.6, x1=4.8, fillcolor="green", opacity=0.2, annotation_text="LTF1")
            fig.add_vrect(x0=4.8, x1=8.0, fillcolor="blue", opacity=0.2, annotation_text="LTF2")
            
            fig.update_layout(
                title="LTF时域波形 (循环前缀 + 双重复)",
                xaxis_title="时间 (μs)",
                yaxis_title="幅度",
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 📊 LTF参数")
            st.markdown(f"""
            **序列长度:** 80 samples  
            **循环前缀:** 32 samples  
            **LTF符号:** 64 samples × 2  
            **持续时间:** 8 μs  
            **功能:** 精确同步、信道估计
            """)
            
            # LTF功率谱
            ltf_power = np.abs(ltf_complete)**2
            avg_power = np.mean(ltf_power)
            peak_power = np.max(ltf_power)
            
            st.markdown(f"""
            **平均功率:** {avg_power:.3f}  
            **峰值功率:** {peak_power:.3f}  
            **峰均比:** {10*np.log10(peak_power/avg_power):.1f} dB
            """)
    
    elif view_mode == "频域分析":
        col1, col2 = st.columns(2)
        
        with col1:
            # LTF频域幅度
            fig = go.Figure()
            
            subcarrier_indices = np.arange(-32, 32)
            ltf_shifted = np.fft.fftshift(ltf_freq)
            
            # 区分数据子载波和导频子载波
            data_mask = np.zeros(64, dtype=bool)
            pilot_mask = np.zeros(64, dtype=bool)
            
            for idx in wifi.data_indices:
                if -32 <= idx < 32:
                    data_mask[idx + 32] = True
            
            for idx in wifi.pilot_indices:
                if -32 <= idx < 32:
                    pilot_mask[idx + 32] = True
            
            fig.add_trace(go.Scatter(
                x=subcarrier_indices[data_mask],
                y=np.abs(ltf_shifted[data_mask]),
                mode='markers',
                marker=dict(size=8, color='blue'),
                name='数据子载波'
            ))
            
            fig.add_trace(go.Scatter(
                x=subcarrier_indices[pilot_mask],
                y=np.abs(ltf_shifted[pilot_mask]),
                mode='markers',
                marker=dict(size=12, color='red', symbol='diamond'),
                name='导频子载波'
            ))
            
            fig.update_layout(
                title="LTF频域幅度特性",
                xaxis_title="子载波索引",
                yaxis_title="幅度",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # LTF频域相位
            fig_phase = go.Figure()
            
            ltf_phase = np.angle(ltf_shifted)
            
            fig_phase.add_trace(go.Scatter(
                x=subcarrier_indices,
                y=ltf_phase,
                mode='markers+lines',
                marker=dict(size=6, color='green'),
                name='LTF相位'
            ))
            
            fig_phase.update_layout(
                title="LTF频域相位特性",
                xaxis_title="子载波索引",
                yaxis_title="相位 (弧度)",
                height=400
            )
            
            st.plotly_chart(fig_phase, use_container_width=True)
    
    else:  # 信道估计
        st.markdown("### 🔍 基于LTF的信道估计演示")
        
        # 模拟信道
        channel_type = st.selectbox("选择信道类型", ["理想信道", "多径衰落", "AWGN", "频率选择性衰落"])
        
        if channel_type == "理想信道":
            channel_response = np.ones(64, dtype=complex)
        elif channel_type == "多径衰落":
            # 简单的两径模型
            delay = st.slider("多径延迟 (samples)", 1, 10, 3)
            alpha = st.slider("多径衰减", 0.1, 0.9, 0.3)
            channel_response = np.ones(64, dtype=complex)
            channel_response += alpha * np.exp(-1j * 2 * np.pi * np.arange(64) * delay / 64)
        elif channel_type == "AWGN":
            snr_db = st.slider("信噪比 (dB)", 0, 30, 20)
            noise_power = 10**(-snr_db/10)
            noise = np.sqrt(noise_power/2) * (np.random.randn(64) + 1j*np.random.randn(64))
            channel_response = np.ones(64, dtype=complex) + noise
        else:  # 频率选择性衰落
            # 简单的频率选择性信道
            freq_response = 1 + 0.5 * np.cos(2 * np.pi * np.arange(64) / 64)
            channel_response = freq_response * np.exp(1j * np.pi * np.arange(64) / 32)
        
        # 接收到的LTF (经过信道)
        received_ltf = ltf_freq * channel_response
        
        # 信道估计
        estimated_channel = received_ltf / (ltf_freq + 1e-10)  # 避免除零
        
        col1, col2 = st.columns(2)
        
        with col1:
            # 真实信道 vs 估计信道 (幅度)
            fig = go.Figure()
            
            subcarrier_indices = np.arange(64)
            
            fig.add_trace(go.Scatter(
                x=subcarrier_indices,
                y=np.abs(channel_response),
                name='真实信道',
                line=dict(color='blue', width=3)
            ))
            
            fig.add_trace(go.Scatter(
                x=subcarrier_indices,
                y=np.abs(estimated_channel),
                name='估计信道',
                line=dict(color='red', dash='dash', width=2)
            ))
            
            fig.update_layout(
                title="信道幅度响应",
                xaxis_title="子载波索引",
                yaxis_title="幅度",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # 信道相位响应
            fig_phase = go.Figure()
            
            fig_phase.add_trace(go.Scatter(
                x=subcarrier_indices,
                y=np.angle(channel_response),
                name='真实信道相位',
                line=dict(color='blue', width=3)
            ))
            
            fig_phase.add_trace(go.Scatter(
                x=subcarrier_indices,
                y=np.angle(estimated_channel),
                name='估计信道相位',
                line=dict(color='red', dash='dash', width=2)
            ))
            
            fig_phase.update_layout(
                title="信道相位响应",
                xaxis_title="子载波索引",
                yaxis_title="相位 (弧度)",
                height=400
            )
            
            st.plotly_chart(fig_phase, use_container_width=True)
        
        # 估计误差分析
        mse = np.mean(np.abs(channel_response - estimated_channel)**2)
        st.metric("信道估计均方误差 (MSE)", f"{mse:.6f}")
    
    # LTF原理说明
    st.markdown("### 📚 LTF原理")
    st.markdown("""
    <div class="formula-box">
    <h4>长训练序列的作用</h4>
    <ul>
    <li><strong>精确时间同步:</strong> 利用重复结构进行精确定时</li>
    <li><strong>精确频率同步:</strong> 频率偏移的精确估计和补偿</li>
    <li><strong>信道估计:</strong> 估计每个子载波的信道响应</li>
    <li><strong>相位跟踪:</strong> 补偿相位噪声和频率偏移</li>
    </ul>
    
    <h4>信道估计公式</h4>
    <p>接收到的LTF信号:</p>
    $$Y_k = H_k \\cdot X_k + N_k$$
    <p>信道估计:</p>
    $$\\hat{H}_k = \\frac{Y_k}{X_k}$$
    <p>其中 $X_k$ 是已知的LTF频域序列，$H_k$ 是信道响应</p>
    </div>
    """, unsafe_allow_html=True)

elif selected == "完整帧结构":
    st.markdown('<div class="section-header">📦 完整802.11a帧结构</div>', unsafe_allow_html=True)
    
    # 构建完整PHY帧
    def build_complete_phy_frame():
        """构建完整的802.11a PHY帧"""
        stf_complete = signal_data['stf_complete']
        ltf_complete = signal_data['ltf_complete']
        
        # 生成SIGNAL字段 (简化版)
        signal_bits = np.array([0,1,1,0,1,0,0,1] * 3)  # 24 bits SIGNAL字段
        signal_symbols = wifi.modulate_data(signal_bits, 'BPSK')  # SIGNAL总是用BPSK
        signal_freq = wifi.create_ofdm_symbol(signal_symbols[:48], add_pilots=True)
        _, signal_ofdm = wifi.ifft_and_add_cp(signal_freq)
        
        # 生成数据符号
        n_data_symbols = st.slider("数据OFDM符号数", 1, 8, 4)
        data_symbols_list = []
        
        for i in range(n_data_symbols):
            bits_per_symbol = 48 * wifi.modulation_schemes[modulation]['bits_per_symbol']
            random_bits = wifi.generate_random_bits(bits_per_symbol)
            data_syms = wifi.modulate_data(random_bits, modulation)
            freq_domain = wifi.create_ofdm_symbol(data_syms)
            _, cp_symbol = wifi.ifft_and_add_cp(freq_domain)
            data_symbols_list.append(freq_domain)
        
        return {
            'stf_time': stf_complete,
            'ltf_time': ltf_complete,
            'signal_time': signal_ofdm,
            'data_symbols_freq': data_symbols_list,
            'n_data_symbols': n_data_symbols
        }
    
    frame_data = build_complete_phy_frame()
    
    # 可选择的显示模式
    display_mode = st.radio("显示模式", ["3D PHY帧结构", "帧时域波形", "频域子载波分布", "功率谱分析"], horizontal=True)
    
    if display_mode == "3D PHY帧结构":
        st.markdown("### 🌊 3D PHY帧可视化 - 时间×频率×幅度")
        
        # 创建美观的3D PHY帧可视化
        def create_3d_phy_frame():
            # 时间轴定义 (微秒)
            stf_duration = 8.0  # STF: 8μs
            ltf_duration = 8.0  # LTF: 8μs  
            signal_duration = 4.0  # SIGNAL: 4μs
            symbol_duration = 4.0  # 每个数据符号: 4μs
            
            total_duration = stf_duration + ltf_duration + signal_duration + frame_data['n_data_symbols'] * symbol_duration
            time_points = np.linspace(0, total_duration, int(total_duration * 5))  # 5点/μs的时间分辨率
            
            # 频率轴定义 (MHz) - 64个子载波，20MHz带宽
            freq_points = np.linspace(-10, 10, 64)  # -10MHz到+10MHz
            
            # 创建时频网格
            T, F = np.meshgrid(time_points, freq_points)
            Z = np.zeros_like(T)  # 幅度值
            
            # 子载波类型标记
            subcarrier_types = np.zeros(64)  # 0: 零载波, 1: 数据载波, 2: 导频载波
            
            # 标记数据子载波和导频子载波
            for idx in wifi.data_indices:
                subcarrier_types[idx + 32] = 1  # 数据子载波
            for idx in wifi.pilot_indices:
                subcarrier_types[idx + 32] = 2  # 导频子载波
            
            # 填充不同时间段的数据
            time_idx = 0
            
            # STF段 (0-8μs) - 只有特定子载波有能量
            stf_end_idx = np.searchsorted(time_points, stf_duration)
            stf_freq = signal_data['stf_freq']
            stf_power = np.abs(stf_freq) * 2.0  # STF功率较高
            for t_idx in range(stf_end_idx):
                Z[:, t_idx] = stf_power
            
            # LTF段 (8-16μs) - 所有数据和导频子载波有能量
            ltf_start_idx = stf_end_idx
            ltf_end_idx = np.searchsorted(time_points, stf_duration + ltf_duration)
            ltf_freq = signal_data['ltf_freq']
            ltf_power = np.abs(ltf_freq) * 1.5
            for t_idx in range(ltf_start_idx, ltf_end_idx):
                Z[:, t_idx] = ltf_power
            
            # SIGNAL段 (16-20μs) - BPSK调制，功率较低
            signal_start_idx = ltf_end_idx
            signal_end_idx = np.searchsorted(time_points, stf_duration + ltf_duration + signal_duration)
            signal_power = np.ones(64) * 0.8
            signal_power[subcarrier_types == 0] = 0  # 零子载波无功率
            signal_power[subcarrier_types == 2] = 1.0  # 导频子载波
            for t_idx in range(signal_start_idx, signal_end_idx):
                Z[:, t_idx] = signal_power
            
            # 数据段 - 根据调制方式变化功率
            data_start_idx = signal_end_idx
            modulation_power = {
                'BPSK': 0.7, 'QPSK': 1.0, '16QAM': 1.3, '64QAM': 1.6
            }
            base_power = modulation_power.get(modulation, 1.0)
            
            for sym_idx, data_freq in enumerate(frame_data['data_symbols_freq']):
                sym_start_time = stf_duration + ltf_duration + signal_duration + sym_idx * symbol_duration
                sym_end_time = sym_start_time + symbol_duration
                sym_start_idx = np.searchsorted(time_points, sym_start_time)
                sym_end_idx = np.searchsorted(time_points, sym_end_time)
                
                data_power = np.abs(data_freq) * base_power
                for t_idx in range(sym_start_idx, sym_end_idx):
                    if t_idx < len(time_points):
                        Z[:, t_idx] = data_power
            
            return T, F, Z, time_points, freq_points, subcarrier_types
        
        T, F, Z, time_points, freq_points, subcarrier_types = create_3d_phy_frame()
        
        # 创建彩色映射，区分不同子载波类型
        colors = np.zeros_like(Z)
        for i in range(64):
            if subcarrier_types[i] == 1:  # 数据子载波 - 蓝色系
                colors[i, :] = Z[i, :] * 0.8
            elif subcarrier_types[i] == 2:  # 导频子载波 - 红色系  
                colors[i, :] = Z[i, :] * 1.2
            else:  # 零子载波 - 灰色
                colors[i, :] = 0
        
        # 创建立体块状的3D可视化 - 类似参考图片的风格
        fig_3d = go.Figure()
        
        def create_block_mesh(x_start, x_end, y_start, y_end, z_start, z_end):
            """创建一个立体块的顶点和面"""
            # 8个顶点
            vertices = np.array([
                [x_start, y_start, z_start],  # 0
                [x_end, y_start, z_start],    # 1
                [x_end, y_end, z_start],      # 2
                [x_start, y_end, z_start],    # 3
                [x_start, y_start, z_end],    # 4
                [x_end, y_start, z_end],      # 5
                [x_end, y_end, z_end],        # 6
                [x_start, y_end, z_end]       # 7
            ])
            
            # 12个三角形面 (每个面用2个三角形)
            faces = np.array([
                [0, 1, 2], [0, 2, 3],  # 底面
                [4, 7, 6], [4, 6, 5],  # 顶面
                [0, 4, 5], [0, 5, 1],  # 前面
                [2, 6, 7], [2, 7, 3],  # 后面
                [0, 3, 7], [0, 7, 4],  # 左面
                [1, 5, 6], [1, 6, 2]   # 右面
            ])
            
            return vertices, faces
        
        # 使用全局定义的帧段结构 - 根据选择的WiFi标准
        time_segments = []
        for segment in frame_segments:
            time_segments.append({
                'name': segment['name'],
                'start': segment['start'],
                'end': segment['end'],
                'color': segment['color'],
                'pattern': 'solid'
            })
        
        # 频率轴参数
        freq_step = 20/64  # 每个子载波的带宽
        subcarrier_width = freq_step * 0.8  # 子载波块的宽度
        
        # 为每个时间段和子载波创建立体块
        for segment in time_segments:
            t_start = segment['start']
            t_end = segment['end']
            segment_duration = t_end - t_start
            
            # 为每个子载波创建块
            for i, freq in enumerate(freq_points):
                subcarrier_type = subcarrier_types[i]
                
                # 根据子载波类型决定是否显示和高度 - 降低高度使图更美观
                if segment['name'] in ['Preamble (STF)', 'Preamble (LTF)']:
                    if subcarrier_type == 0 and segment['name'] == 'Preamble (STF)':
                        continue  # STF的零子载波不显示
                    height = 0.8 if subcarrier_type == 2 else 0.5  # 导频子载波稍高
                else:  # SIGNAL 或 DATA
                    if subcarrier_type == 0:
                        continue  # 零子载波不显示
                    height = 0.7 if subcarrier_type == 2 else 0.5
                
                # 导频子载波用橙色
                if subcarrier_type == 2:
                    color = 'rgba(255, 165, 0, 0.9)'  # 橙色导频
                else:
                    color = segment['color']
                
                # 创建立体块
                vertices, faces = create_block_mesh(
                    t_start, t_end,
                    freq - subcarrier_width/2, freq + subcarrier_width/2,
                    0, height
                )
                
                # 添加到图中
                fig_3d.add_trace(go.Mesh3d(
                    x=vertices[:, 0],
                    y=vertices[:, 1], 
                    z=vertices[:, 2],
                    i=faces[:, 0],
                    j=faces[:, 1],
                    k=faces[:, 2],
                    color=color,
                    opacity=0.8,
                    name=f"{segment['name']}_SC{i}",
                    showlegend=False,
                    hovertemplate=f"<b>{segment['name']}</b><br>" +
                                f"子载波: {i-32}<br>" +
                                f"频率: {freq:.1f} MHz<br>" +
                                f"时间: {t_start}-{t_end} μs<br>" +
                                f"类型: {'导频' if subcarrier_type == 2 else '数据' if subcarrier_type == 1 else '零载波'}<extra></extra>"
                ))
        
        # 添加幅度漂移补偿的标注 - 类似参考图中的箭头和文字
        # 在DATA段的导频子载波上方添加箭头指示
        data_start_time = 20
        data_end_time = 20 + frame_data['n_data_symbols'] * 4
        
        # 添加文字标注
        fig_3d.add_trace(go.Scatter3d(
            x=[data_start_time + (data_end_time - data_start_time)/2],
            y=[8],  # 在正频率区域
            z=[2.5],
            mode='text',
            text=['Amplitude drift compensation'],
            textfont=dict(size=14, color='black'),
            showlegend=False,
            hoverinfo='skip'
        ))
        
        # 添加导频标注
        # 计算导频子载波的频率位置
        pilot_freq_indices = [idx + 32 for idx in wifi.pilot_indices]  # 转换为64点FFT索引
        pilot_freq = freq_points[pilot_freq_indices[0]]  # 第一个导频子载波的频率
        
        fig_3d.add_trace(go.Scatter3d(
            x=[data_end_time + 1],
            y=[pilot_freq],
            z=[0.8],
            mode='text',
            text=['pilot'],
            textfont=dict(size=12, color='darkorange'),
            showlegend=False,
            hoverinfo='skip'
        ))
        
        # 添加大字体的段标注 - 基于当前WiFi标准
        segments_labels = []
        for segment in time_segments:
            segments_labels.append({
                'name': segment['name'],
                'x': (segment['start'] + segment['end']) / 2,
                'y': 0,
                'z': 1.0,
                'color': segment['color']
            })
        
        for label in segments_labels:
            fig_3d.add_trace(go.Scatter3d(
                x=[label['x']],
                y=[label['y']],
                z=[label['z']],
                mode='text',
                text=[label['name']],
                textfont=dict(size=20, color=label['color'], family='Arial Black'),
                showlegend=False,
                hoverinfo='skip'
            ))
        
        # 设置3D图的布局 - 类似参考图的视角
        fig_3d.update_layout(
            title=f"{wifi_standard} PHY Frame 3D Structure - Block Visualization",
            scene=dict(
                xaxis_title="Time (μs)",
                yaxis_title="Frequency (MHz)", 
                zaxis_title="Amplitude",
                camera=dict(
                    eye=dict(x=1.8, y=1.2, z=1.5)  # 调整视角更接近参考图
                ),
                aspectratio=dict(x=3, y=1.5, z=1),  # 调整比例
                xaxis=dict(
                    showgrid=True,
                    gridcolor='lightgray',
                    gridwidth=1,
                    showline=True,
                    linecolor='black',
                    linewidth=2
                ),
                yaxis=dict(
                    showgrid=True,
                    gridcolor='lightgray', 
                    gridwidth=1,
                    showline=True,
                    linecolor='black',
                    linewidth=2
                ),
                zaxis=dict(
                    showgrid=True,
                    gridcolor='lightgray',
                    gridwidth=1,
                    showline=True,
                    linecolor='black',
                    linewidth=2
                ),
                bgcolor='white'
            ),
            height=800,
            showlegend=False,
            margin=dict(l=0, r=0, t=50, b=0)
        )
        
        st.plotly_chart(fig_3d, use_container_width=True)
        
        # 添加帧结构说明 - 类似参考图的风格
        st.markdown("### 📋 PHY Frame Structure Components")
        
        # 动态创建列数
        num_segments = len(frame_segments)
        cols = st.columns(min(num_segments, 4))  # 最多4列
        
        for i, segment in enumerate(frame_segments):
            col_idx = i % 4  # 如果超过4个段，换行显示
            with cols[col_idx]:
                color_emoji = "🔵" if "STF" in segment['name'] or "LTF" in segment['name'] else "🟡" if "SIG" in segment['name'] else "🔴"
                st.markdown(f"""
                **{color_emoji} {segment['name']}**
                - **时间:** {segment['start']}-{segment['end']}μs
                - **功能:** {segment['description']}
                - **颜色:** {segment['color']}
                """)
        
        # 添加导频子载波说明
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🟠 Pilot Subcarriers (导频子载波)
            - **位置:** 子载波 -21, -7, +7, +21
            - **功能:** 幅度漂移补偿 & 相位跟踪
            - **调制:** 固定BPSK (+1, +1, +1, -1)
            - **显示:** 橙色高亮立体块
            """)
        
        with col2:
            st.markdown("""
            ### 📊 Key Features
            - **Frequency:** 64 subcarriers across 20MHz
            - **Phase/Amplitude correction:** IEEE required
            - **Amplitude drift compensation:** IEEE optional
            - **Data tracking/estimation:** Vendor optional
            """)
    
    elif display_mode == "帧时域波形":
        # 构建完整时域波形
        complete_frame = []
        complete_frame.extend(frame_data['stf_time'])
        complete_frame.extend(frame_data['ltf_time']) 
        complete_frame.extend(frame_data['signal_time'])
        
        # 添加数据符号的时域波形
        for freq_domain in frame_data['data_symbols_freq']:
            time_domain = np.fft.ifft(np.fft.ifftshift(freq_domain))
            cp_symbol = np.concatenate([time_domain[-wifi.N_CP:], time_domain])
            complete_frame.extend(cp_symbol)
        
        complete_frame = np.array(complete_frame)
        time_axis = np.arange(len(complete_frame)) / wifi.sample_rate * 1e6
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=time_axis,
            y=np.abs(complete_frame),
            name='帧包络',
            fill='tonexty',
            line=dict(color='purple', width=2)
        ))
        
        # 标注各个部分
        stf_end = len(frame_data['stf_time']) / wifi.sample_rate * 1e6
        ltf_end = (len(frame_data['stf_time']) + len(frame_data['ltf_time'])) / wifi.sample_rate * 1e6
        signal_end = ltf_end + len(frame_data['signal_time']) / wifi.sample_rate * 1e6
        
        fig.add_vrect(x0=0, x1=stf_end, fillcolor="red", opacity=0.2, annotation_text="STF")
        fig.add_vrect(x0=stf_end, x1=ltf_end, fillcolor="green", opacity=0.2, annotation_text="LTF")
        fig.add_vrect(x0=ltf_end, x1=signal_end, fillcolor="yellow", opacity=0.2, annotation_text="SIGNAL")
        
        # 标注数据符号
        current_time = signal_end
        symbol_duration = 80 / wifi.sample_rate * 1e6
        
        for i in range(frame_data['n_data_symbols']):
            fig.add_vrect(
                x0=current_time,
                x1=current_time + symbol_duration, 
                fillcolor="blue",
                opacity=0.1,
                annotation_text=f"DATA{i+1}"
            )
            current_time += symbol_duration
        
        fig.update_layout(
            title="802.11a完整PHY帧时域波形",
            xaxis_title="时间 (μs)",
            yaxis_title="幅度",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    elif display_mode == "频域子载波分布":
        st.markdown("### 📊 频域子载波功率分布")
        
        # 创建子载波功率分布的可视化
        fig_subcarrier = make_subplots(
            rows=2, cols=2,
            subplot_titles=("STF频域", "LTF频域", "SIGNAL频域", "数据频域"),
            specs=[[{"type": "scatter"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "scatter"}]]
        )
        
        subcarrier_indices = np.arange(-32, 32)
        
        # STF频域
        stf_power = np.abs(np.fft.fftshift(signal_data['stf_freq']))
        colors_stf = ['red' if i in [idx + 32 for idx in wifi.pilot_indices] else 
                     'blue' if i in [idx + 32 for idx in wifi.data_indices] else 'gray' 
                     for i in range(64)]
        
        fig_subcarrier.add_trace(
            go.Bar(x=subcarrier_indices, y=stf_power, name='STF', 
                  marker_color=colors_stf, opacity=0.8),
            row=1, col=1
        )
        
        # LTF频域
        ltf_power = np.abs(np.fft.fftshift(signal_data['ltf_freq']))
        fig_subcarrier.add_trace(
            go.Bar(x=subcarrier_indices, y=ltf_power, name='LTF',
                  marker_color=colors_stf, opacity=0.8),
            row=1, col=2
        )
        
        # SIGNAL频域 (BPSK)
        signal_power = np.ones(64) * 0.8
        # 正确处理数组连接
        active_indices = np.concatenate([wifi.data_indices + 32, wifi.pilot_indices + 32])
        zero_indices = [i for i in range(64) if i not in active_indices]
        signal_power[zero_indices] = 0
        fig_subcarrier.add_trace(
            go.Bar(x=subcarrier_indices, y=signal_power, name='SIGNAL',
                  marker_color=['orange' if signal_power[i] > 0 else 'gray' for i in range(64)], opacity=0.8),
            row=2, col=1
        )
        
        # 数据频域
        if frame_data['data_symbols_freq']:
            data_power = np.abs(np.fft.fftshift(frame_data['data_symbols_freq'][0]))
            fig_subcarrier.add_trace(
                go.Bar(x=subcarrier_indices, y=data_power, name='DATA',
                      marker_color=colors_stf, opacity=0.8),
                row=2, col=2
            )
        
        fig_subcarrier.update_layout(
            title="802.11a各阶段频域子载波分布",
            height=600,
            showlegend=False
        )
        
        # 更新所有子图的x轴
        for i in range(1, 3):
            for j in range(1, 3):
                fig_subcarrier.update_xaxes(title_text="子载波索引", row=i, col=j)
                fig_subcarrier.update_yaxes(title_text="功率", row=i, col=j)
        
        st.plotly_chart(fig_subcarrier, use_container_width=True)
        
        # 添加子载波类型说明
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **🔵 数据子载波 (48个)**
            - 索引: ±1,±2,...,±26 (除导频)
            - 承载用户数据
            - 调制方式可变
            """)
        
        with col2:
            st.markdown("""
            **🔴 导频子载波 (4个)**
            - 索引: ±7, ±21
            - 固定BPSK调制
            - 用于相位跟踪
            """)
        
        with col3:
            st.markdown("""
            **⚫ 零子载波 (12个)**
            - DC和边缘载波
            - 无信号传输
            - 防护频带
            """)
    
    elif display_mode == "功率谱分析":
        st.markdown("### 📈 功率谱密度分析")
        
        # 构建完整时域信号
        complete_frame = []
        complete_frame.extend(frame_data['stf_time'])
        complete_frame.extend(frame_data['ltf_time'])
        complete_frame.extend(frame_data['signal_time'])
        
        for freq_domain in frame_data['data_symbols_freq']:
            time_domain = np.fft.ifft(np.fft.ifftshift(freq_domain))
            cp_symbol = np.concatenate([time_domain[-wifi.N_CP:], time_domain])
            complete_frame.extend(cp_symbol)
        
        complete_frame = np.array(complete_frame)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # 整体功率谱密度
            f, psd = signal.welch(complete_frame, wifi.sample_rate, nperseg=512)
            
            fig_psd = go.Figure()
            fig_psd.add_trace(go.Scatter(
                x=f/1e6,
                y=10*np.log10(psd + 1e-12),
                name='完整帧PSD',
                line=dict(color='blue', width=2),
                fill='tonexty'
            ))
            
            # 标记20MHz带宽
            fig_psd.add_vline(x=-10, line_dash="dash", line_color="red", annotation_text="-10MHz")
            fig_psd.add_vline(x=10, line_dash="dash", line_color="red", annotation_text="+10MHz")
            
            fig_psd.update_layout(
                title="完整PHY帧功率谱密度",
                xaxis_title="频率 (MHz)",
                yaxis_title="功率谱密度 (dB/Hz)",
                height=400
            )
            
            st.plotly_chart(fig_psd, use_container_width=True)
        
        with col2:
            # 不同段的功率谱对比
            fig_compare = go.Figure()
            
            # STF功率谱
            f_stf, psd_stf = signal.welch(frame_data['stf_time'], wifi.sample_rate, nperseg=256)
            fig_compare.add_trace(go.Scatter(
                x=f_stf/1e6,
                y=10*np.log10(psd_stf + 1e-12),
                name='STF',
                line=dict(color='red', width=2)
            ))
            
            # LTF功率谱
            f_ltf, psd_ltf = signal.welch(frame_data['ltf_time'], wifi.sample_rate, nperseg=256)
            fig_compare.add_trace(go.Scatter(
                x=f_ltf/1e6,
                y=10*np.log10(psd_ltf + 1e-12),
                name='LTF',
                line=dict(color='green', width=2)
            ))
            
            # 数据段功率谱
            if frame_data['data_symbols_freq']:
                data_time = np.fft.ifft(np.fft.ifftshift(frame_data['data_symbols_freq'][0]))
                f_data, psd_data = signal.welch(data_time, wifi.sample_rate, nperseg=128)
                fig_compare.add_trace(go.Scatter(
                    x=f_data/1e6,
                    y=10*np.log10(psd_data + 1e-12),
                    name='DATA',
                    line=dict(color='blue', width=2)
                ))
            
            fig_compare.update_layout(
                title="各段功率谱对比",
                xaxis_title="频率 (MHz)",
                yaxis_title="功率谱密度 (dB/Hz)",
                height=400
            )
            
            st.plotly_chart(fig_compare, use_container_width=True)
    
    # 帧结构参数总结
    st.markdown("---")
    st.markdown("### 📊 PHY帧参数总结")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🕒 时间参数")
        total_duration = 8 + 8 + 4 + frame_data['n_data_symbols'] * 4  # STF + LTF + SIGNAL + DATA
        st.markdown(f"""
        **STF持续时间:** 8.0 μs  
        **LTF持续时间:** 8.0 μs  
        **SIGNAL持续时间:** 4.0 μs  
        **数据持续时间:** {frame_data['n_data_symbols'] * 4:.1f} μs  
        **总持续时间:** {total_duration:.1f} μs
        """)
    
    with col2:
        st.markdown("### 🔢 数据统计")
        data_bits = frame_data['n_data_symbols'] * 48 * wifi.modulation_schemes[modulation]['bits_per_symbol']
        
        if total_duration > 0:
            data_rate = data_bits / (total_duration * 1e-6) / 1e6  # Mbps
        else:
            data_rate = 0
            
        st.markdown(f"""
        **数据符号数:** {frame_data['n_data_symbols']}  
        **数据比特数:** {data_bits}  
        **有效数据率:** {data_rate:.1f} Mbps  
        **频谱效率:** {data_rate/20:.2f} bps/Hz  
        **调制方式:** {modulation}
        """)
    
    with col3:
        st.markdown("### 📡 频域参数")
        st.markdown(f"""
        **总带宽:** 20 MHz  
        **子载波间隔:** 312.5 kHz  
        **数据子载波:** 48  
        **导频子载波:** 4  
        **零子载波:** 12  
        **FFT长度:** 64
        """)
    
    # 802.11a标准参数对照
    st.markdown("### 📋 802.11a标准参数对照表")
    
    standard_params = pd.DataFrame({
        '参数': ['FFT大小', '子载波间隔', '符号持续时间', '循环前缀', '数据子载波', '导频子载波', '采样频率', '信道带宽'],
        '数值': ['64', '312.5 kHz', '4 μs', '0.8 μs', '48', '4', '20 MHz', '20 MHz'],
        '当前设置': [
            str(wifi.N_FFT),
            f'{wifi.sample_rate/wifi.N_FFT/1000:.1f} kHz',
            f'{wifi.N_FFT/wifi.sample_rate*1e6:.1f} μs',
            f'{wifi.N_CP/wifi.sample_rate*1e6:.1f} μs',
            str(wifi.N_data),
            str(wifi.N_pilot),
            f'{wifi.sample_rate/1e6:.0f} MHz',
            f'{wifi.sample_rate/1e6:.0f} MHz'
        ]
    })
    
    st.dataframe(standard_params, use_container_width=True)

elif selected == "多标准对比":
    st.markdown('<div class="section-header">📊 WiFi多标准3D帧结构对比</div>', unsafe_allow_html=True)
    
    st.markdown(f"### 🌊 {wifi_standard} 3D帧结构可视化")
    st.info(f"当前显示: {wifi_standard} | 带宽: {bandwidth} | 最大速率: {max_rate}")
    
    # 创建3D可视化
    fig_3d = go.Figure()
    
    # 简化的3D块创建
    for segment in frame_segments:
        t_start, t_end = segment['start'], segment['end']
        
        # 为每个频率创建块
        if wifi_standard == "802.11b":
            # 单载波，只在中心频率创建
            freq_range = [0]
        else:
            # 多载波OFDM - 简化显示
            freq_range = np.linspace(-10, 10, min(subcarriers//4, 16))
        
        for freq in freq_range:
            # 添加立体块
            fig_3d.add_trace(go.Mesh3d(
                x=[t_start, t_end, t_end, t_start, t_start, t_end, t_end, t_start],
                y=[freq-0.5, freq-0.5, freq+0.5, freq+0.5, freq-0.5, freq-0.5, freq+0.5, freq+0.5],
                z=[0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5],  # 降低高度
                i=[0, 0, 0, 4, 4, 2, 2, 1, 1],
                j=[1, 2, 4, 5, 6, 6, 3, 5, 0],
                k=[2, 3, 5, 6, 7, 7, 7, 4, 4],
                color=segment['color'],
                opacity=0.8,
                showlegend=False,
                hovertemplate=f"<b>{segment['name']}</b><br>{segment['description']}<br>时间: {t_start}-{t_end}μs<br>频率: {freq:.1f} MHz<extra></extra>"
            ))
    
    # 添加段标注
    for segment in frame_segments:
        fig_3d.add_trace(go.Scatter3d(
            x=[(segment['start'] + segment['end']) / 2],
            y=[0],
            z=[0.7],
            mode='text',
            text=[segment['name']],
            textfont=dict(size=16, color='black', family='Arial Black'),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    fig_3d.update_layout(
        title=f"{wifi_standard} PHY Frame 3D Structure",
        scene=dict(
            xaxis_title="Time (μs)" if wifi_standard != "802.11b" else "Time (symbols)",
            yaxis_title="Frequency (MHz)",
            zaxis_title="Amplitude",
            camera=dict(eye=dict(x=1.5, y=1.2, z=1.2)),
            bgcolor='white'
        ),
        height=600,
        showlegend=False
    )
    
    st.plotly_chart(fig_3d, use_container_width=True)
    
    # 标准对比表
    st.markdown("### 📋 WiFi标准详细对比")
    
    comparison_data = {
        "标准": ["802.11a", "802.11b", "802.11n", "802.11ax"],
        "年份": ["1999", "1999", "2009", "2019"],
        "频段": ["5 GHz", "2.4 GHz", "2.4/5 GHz", "2.4/5/6 GHz"],
        "带宽": ["20 MHz", "22 MHz", "20/40 MHz", "20/40/80/160 MHz"],
        "调制": ["OFDM", "DSSS/CCK", "OFDM", "OFDMA"],
        "最大速率": ["54 Mbps", "11 Mbps", "600 Mbps", "9.6 Gbps"],
        "子载波": ["64", "1", "64/128", "256/512/1024/2048"],
        "关键特性": ["首个OFDM", "DSSS扩频", "MIMO", "MU-MIMO/OFDMA"]
    }
    
    df = pd.DataFrame(comparison_data)
    st.dataframe(df, use_container_width=True)
    
    # 技术演进说明
    st.markdown("### 🚀 技术演进亮点")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **📈 速率提升历程**
        - 802.11b: 11 Mbps (DSSS/CCK)
        - 802.11a: 54 Mbps (OFDM革命)
        - 802.11n: 600 Mbps (MIMO技术)
        - 802.11ax: 9.6 Gbps (OFDMA+MU-MIMO)
        """)
    
    with col2:
        st.markdown("""
        **🔧 关键技术突破**
        - **OFDM**: 抗多径，高频谱效率
        - **MIMO**: 空间复用，容量倍增
        - **OFDMA**: 多用户并发，延迟降低
        - **1024-QAM**: 更高阶调制，速率提升
        """)

elif selected == "HDL框图设计":
    st.markdown('<div class="section-header">🖥️ HDL实现框图设计</div>', unsafe_allow_html=True)
    
    st.markdown("### 📡 完整WiFi收发链路HDL实现架构")
    
    # 创建发射链路框图
    st.markdown("#### 🚀 发射链路 (TX Chain)")
    
    # 使用Mermaid创建框图
    tx_mermaid = f"""
    graph LR
        A[MAC层比特流] --> B[信道编码<br/>Convolutional/LDPC]
        B --> C[交织器<br/>Interleaver]
        C --> D[调制映射<br/>BPSK/QPSK/16QAM/64QAM]
        D --> E[串并转换<br/>S/P Converter]
        E --> F[子载波映射<br/>Subcarrier Mapping]
        F --> G[导频插入<br/>Pilot Insertion]
        G --> H[IFFT<br/>64/128/256点]
        H --> I[循环前缀<br/>Cyclic Prefix]
        I --> J[加窗<br/>Windowing]
        J --> K[STF/LTF添加<br/>Preamble Insertion]
        K --> L[数字上变频<br/>DUC]
        L --> M[DAC<br/>Digital to Analog]
        M --> N[RF前端<br/>PA + 天线]
        
        style A fill:#e1f5fe
        style N fill:#f3e5f5
        style H fill:#fff3e0
        style K fill:#e8f5e8
    """
    
    # 创建放大的发射链路图表
    st.components.v1.html(f"""
    <div class="mermaid" style="transform: scale(1.2); transform-origin: top left; margin-bottom: 50px;">
    {tx_mermaid}
    </div>
    <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
    <script>
    mermaid.initialize({{
        startOnLoad: true,
        theme: 'default',
        flowchart: {{
            nodeSpacing: 50,
            rankSpacing: 80,
            curve: 'basis'
        }}
    }});
    </script>
    """, height=600)
    
    # 创建接收链路框图
    st.markdown("#### 📡 接收链路 (RX Chain)")
    
    rx_mermaid = f"""
    graph LR
        A[RF天线] --> B[LNA + 滤波器<br/>RF Frontend]
        B --> C[ADC<br/>Analog to Digital]
        C --> D[数字下变频<br/>DDC]
        D --> E[AGC<br/>自动增益控制]
        E --> F[STF检测<br/>粗同步]
        F --> G[CFO粗估计<br/>载频偏移]
        G --> H[LTF检测<br/>精同步]
        H --> I[信道估计<br/>Channel Estimation]
        I --> J[FFT<br/>64/128/256点]
        J --> K[信道均衡<br/>Channel Equalization]
        K --> L[导频提取<br/>Pilot Extraction]
        L --> M[解调<br/>BPSK/QPSK/16QAM/64QAM]
        M --> N[并串转换<br/>P/S Converter]
        N --> O[去交织<br/>De-interleaver]
        O --> P[信道解码<br/>Viterbi/LDPC]
        P --> Q[MAC层比特流]
        
        style A fill:#f3e5f5
        style Q fill:#e1f5fe
        style J fill:#fff3e0
        style I fill:#e8f5e8
    """
    
    # 创建放大的接收链路图表
    st.components.v1.html(f"""
    <div class="mermaid" style="transform: scale(1.2); transform-origin: top left; margin-bottom: 50px;">
    {rx_mermaid}
    </div>
    <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
    <script>
    mermaid.initialize({{
        startOnLoad: true,
        theme: 'default',
        flowchart: {{
            nodeSpacing: 50,
            rankSpacing: 80,
            curve: 'basis'
        }}
    }});
    </script>
    """, height=600)
    
    # HDL实现要点
    st.markdown("### 🛠️ HDL实现关键模块")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **🔧 发射端关键模块**
        
        **1. IFFT/FFT引擎**
        - 基4/基8 FFT算法
        - 流水线架构，降低延迟
        - 64/128/256点可配置
        
        **2. 前导序列生成器**
        - STF: 特定子载波模式
        - LTF: 信道估计训练序列
        - 可配置不同WiFi标准
        
        **3. 调制器**
        - 查找表(LUT)实现
        - 支持BPSK/QPSK/16QAM/64QAM
        - 低资源消耗设计
        """)
    
    with col2:
        st.markdown("""
        **📡 接收端关键模块**
        
        **1. 同步模块**
        - 滑动相关器检测STF
        - 精确定时恢复
        - 载频偏移估计与补偿
        
        **2. 信道估计器**
        - 基于LTF的LS/MMSE估计
        - 导频辅助跟踪
        - 时变信道适应
        
        **3. 均衡器**
        - 频域ZF/MMSE均衡
        - 自适应算法
        - 低复杂度实现
        """)
    
    # 资源消耗分析
    st.markdown("### 📊 FPGA资源消耗估算")
    
    resource_data = {
        "模块": ["FFT/IFFT引擎", "调制解调器", "同步模块", "信道估计", "均衡器", "总计"],
        "LUT": ["2,500", "800", "1,200", "1,800", "1,500", "7,800"],
        "FF": ["3,000", "600", "1,500", "2,200", "1,800", "9,100"],
        "BRAM": ["8", "4", "6", "12", "8", "38"],
        "DSP": ["16", "8", "4", "12", "16", "56"]
    }
    
    resource_df = pd.DataFrame(resource_data)
    st.dataframe(resource_df, use_container_width=True)
    
    # 性能指标
    st.markdown("### ⚡ 性能指标")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("最大时钟频率", "200 MHz", "±10%")
    with col2:
        st.metric("处理延迟", "< 10 μs", "发射端")
    with col3:
        st.metric("功耗估算", "< 2W", "FPGA实现")
    with col4:
        st.metric("误码率", "< 1e-6", "@20dB SNR")

elif selected == "完整链路动画":
    st.markdown('<div class="section-header">🎬 完整信号处理链路动画演示</div>', unsafe_allow_html=True)
    
    st.markdown("### 📊 从比特到OFDM的完整处理流程")
    
    # 动画控制
    col1, col2, col3 = st.columns(3)
    with col1:
        animation_speed = st.slider("动画速度", 0.5, 3.0, 1.0, 0.5)
    with col2:
        auto_play = st.checkbox("自动播放", value=False)
    with col3:
        step = st.slider("处理步骤", 0, 6, 0, 1)
    
    # 定义处理步骤
    steps = [
        "原始比特序列",
        "信道编码(2倍长度)",
        "交织处理",
        "QPSK调制映射",
        "串并转换",
        "I/Q分离",
        "OFDM调制"
    ]
    
    st.markdown(f"**当前步骤: {steps[step]}**")
    
    # 示例数据
    original_bits = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1])  # 12位原始数据
    
    # 创建子图布局
    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=[
            "步骤1: 原始比特", "步骤2: 信道编码", "步骤3: 交织",
            "步骤4: QPSK调制", "步骤5: 串并转换", "步骤6: I/Q分离",
            "步骤7: OFDM调制 (频域)", "OFDM时域信号", "最终波形"
        ],
        specs=[[{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}],
               [{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}],
               [{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}]]
    )
    
    # 步骤1: 原始比特
    if step >= 0:
        fig.add_trace(
            go.Scatter(
                x=list(range(len(original_bits))),
                y=original_bits,
                mode='markers+lines',
                line=dict(shape='hv', width=3, color='blue'),
                marker=dict(size=8, color='blue'),
                name='原始比特'
            ),
            row=1, col=1
        )
    
    # 步骤2: 信道编码 (简单重复编码，长度变为2倍)
    if step >= 1:
        encoded_bits = np.repeat(original_bits, 2)  # 简单的重复编码
        fig.add_trace(
            go.Scatter(
                x=list(range(len(encoded_bits))),
                y=encoded_bits,
                mode='markers+lines',
                line=dict(shape='hv', width=2, color='green'),
                marker=dict(size=6, color='green'),
                name='编码后比特'
            ),
            row=1, col=2
        )
    
    # 步骤3: 交织
    if step >= 2:
        # 简单的块交织
        interleaved_bits = encoded_bits.reshape(4, 6).T.flatten()  # 4x6矩阵转置后展平
        fig.add_trace(
            go.Scatter(
                x=list(range(len(interleaved_bits))),
                y=interleaved_bits,
                mode='markers+lines',
                line=dict(shape='hv', width=2, color='orange'),
                marker=dict(size=6, color='orange'),
                name='交织后比特'
            ),
            row=1, col=3
        )
    
    # 步骤4: QPSK调制
    if step >= 3:
        # QPSK调制：每2个比特映射为一个复数符号
        qpsk_symbols = []
        for i in range(0, len(interleaved_bits), 2):
            if i+1 < len(interleaved_bits):
                bit_pair = [interleaved_bits[i], interleaved_bits[i+1]]
                if bit_pair == [0, 0]:
                    qpsk_symbols.append(1+1j)
                elif bit_pair == [0, 1]:
                    qpsk_symbols.append(-1+1j)
                elif bit_pair == [1, 0]:
                    qpsk_symbols.append(1-1j)
                else:  # [1, 1]
                    qpsk_symbols.append(-1-1j)
        
        qpsk_symbols = np.array(qpsk_symbols) / np.sqrt(2)  # 归一化
        
        # 星座图
        fig.add_trace(
            go.Scatter(
                x=qpsk_symbols.real,
                y=qpsk_symbols.imag,
                mode='markers',
                marker=dict(size=10, color='red'),
                name='QPSK符号'
            ),
            row=2, col=1
        )
    
    # 步骤5: 串并转换
    if step >= 4:
        # 显示符号索引
        symbol_indices = list(range(len(qpsk_symbols)))
        fig.add_trace(
            go.Scatter(
                x=symbol_indices,
                y=np.abs(qpsk_symbols),
                mode='markers+lines',
                marker=dict(size=8, color='purple'),
                name='并行符号'
            ),
            row=2, col=2
        )
    
    # 步骤6: I/Q分离
    if step >= 5:
        # I分量
        fig.add_trace(
            go.Scatter(
                x=symbol_indices,
                y=qpsk_symbols.real,
                mode='markers+lines',
                line=dict(color='blue'),
                name='I分量'
            ),
            row=2, col=3
        )
        
        # Q分量
        fig.add_trace(
            go.Scatter(
                x=symbol_indices,
                y=qpsk_symbols.imag,
                mode='markers+lines',
                line=dict(color='red'),
                name='Q分量'
            ),
            row=2, col=3
        )
    
    # 步骤7: OFDM调制
    if step >= 6:
        # 创建OFDM符号 - 将符号映射到子载波
        ofdm_freq = np.zeros(64, dtype=complex)
        
        # 将QPSK符号放置到数据子载波上
        data_indices = wifi.data_indices[:len(qpsk_symbols)]  # 取前面几个数据子载波
        for i, symbol in enumerate(qpsk_symbols):
            if i < len(data_indices):
                ofdm_freq[data_indices[i] + 32] = symbol
        
        # 添加导频子载波
        for i, idx in enumerate(wifi.pilot_indices):
            ofdm_freq[idx + 32] = wifi.pilot_values[i]
        
        # 频域显示
        freq_indices = np.arange(-32, 32)
        freq_shifted = np.fft.fftshift(ofdm_freq)
        
        fig.add_trace(
            go.Scatter(
                x=freq_indices,
                y=np.abs(freq_shifted),
                mode='markers+lines',
                marker=dict(size=6),
                line=dict(color='darkgreen'),
                name='OFDM频域'
            ),
            row=3, col=1
        )
        
        # IFFT得到时域信号
        ofdm_time = np.fft.ifft(ofdm_freq)
        
        fig.add_trace(
            go.Scatter(
                x=list(range(len(ofdm_time))),
                y=ofdm_time.real,
                mode='lines',
                line=dict(color='darkblue'),
                name='时域实部'
            ),
            row=3, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=list(range(len(ofdm_time))),
                y=ofdm_time.imag,
                mode='lines',
                line=dict(color='darkred'),
                name='时域虚部'
            ),
            row=3, col=2
        )
        
        # 添加循环前缀
        cp_length = 16
        ofdm_with_cp = np.concatenate([ofdm_time[-cp_length:], ofdm_time])
        
        fig.add_trace(
            go.Scatter(
                x=list(range(len(ofdm_with_cp))),
                y=np.abs(ofdm_with_cp),
                mode='lines',
                fill='tonexty',
                line=dict(color='purple'),
                name='最终OFDM信号'
            ),
            row=3, col=3
        )
    
    # 更新布局
    fig.update_layout(
        title="完整802.11a信号处理链路动画",
        height=800,
        showlegend=False
    )
    
    # 更新所有子图的轴标签
    for i in range(1, 4):
        for j in range(1, 4):
            fig.update_xaxes(title_text="样本/索引", row=i, col=j)
            fig.update_yaxes(title_text="幅度", row=i, col=j)
    
    st.plotly_chart(fig, use_container_width=True)
    
    # 处理步骤说明
    step_descriptions = {
        0: "**原始比特序列**: 12位随机二进制数据，这是要传输的原始信息。",
        1: "**信道编码**: 通过重复编码增加冗余，提高抗干扰能力，数据长度变为24位。",
        2: "**交织处理**: 重新排列比特顺序，将突发错误分散，提高纠错能力。",
        3: "**QPSK调制**: 每2个比特映射为一个复数符号，形成星座图上的点。",
        4: "**串并转换**: 将串行符号流转换为并行流，准备映射到不同子载波。",
        5: "**I/Q分离**: 分离复数符号的实部(I)和虚部(Q)分量。",
        6: "**OFDM调制**: 将符号映射到子载波，执行IFFT变换，添加循环前缀。"
    }
    
    st.markdown("### 📝 当前步骤详解")
    st.info(step_descriptions[step])
    
    # 技术参数显示
    if step >= 6:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("原始比特数", len(original_bits))
        with col2:
            st.metric("编码后比特数", len(encoded_bits) if step >= 1 else 0)
        with col3:
            st.metric("QPSK符号数", len(qpsk_symbols) if step >= 3 else 0)
        with col4:
            st.metric("OFDM符号长度", 80 if step >= 6 else 0)

elif selected == "网站发布":
    st.markdown('<div class="section-header">🌐 网站发布指南</div>', unsafe_allow_html=True)
    
    st.markdown("### 🚀 最简单的发布方式推荐")
    
    # 发布方式对比
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 🥇 **Streamlit Cloud** (推荐)
        **🎯 最傻瓜式，完全免费**
        
        **优点:**
        - ✅ 完全免费
        - ✅ 零配置，一键部署
        - ✅ 自动HTTPS
        - ✅ 与GitHub集成
        - ✅ 自动更新
        
        **步骤:**
        1. 上传代码到GitHub
        2. 登录 share.streamlit.io
        3. 选择仓库，一键部署
        4. 获得公网访问链接
        
        **适合:** 教学演示、原型展示
        """)
    
    with col2:
        st.markdown("""
        ### 🥈 **Heroku**
        **⚡ 简单易用，有免费额度**
        
        **优点:**
        - ✅ 免费额度充足
        - ✅ 支持自定义域名
        - ✅ 自动扩容
        - ✅ 丰富的插件
        
        **步骤:**
        1. 创建Heroku账户
        2. 安装Heroku CLI
        3. 创建Procfile文件
        4. git push heroku main
        
        **适合:** 小型项目、个人网站
        """)
    
    with col3:
        st.markdown("""
        ### 🥉 **Railway/Render**
        **🔄 现代化部署平台**
        
        **优点:**
        - ✅ 现代化界面
        - ✅ 快速部署
        - ✅ 支持多种语言
        - ✅ 自动SSL
        
        **步骤:**
        1. 连接GitHub仓库
        2. 选择Python环境
        3. 自动检测依赖
        4. 一键部署
        
        **适合:** 现代化项目
        """)
    
    st.markdown("---")
    
    # 详细的Streamlit Cloud部署步骤
    st.markdown("## 🎯 **推荐方案: Streamlit Cloud 详细步骤**")
    
    st.markdown("### 📋 准备工作")
    
    with st.expander("📁 第一步: 准备文件", expanded=True):
        st.markdown("""
        确保你的项目文件夹包含以下文件:
        
        ```
        your-project/
        ├── app.py              # 主应用文件
        ├── requirements.txt    # Python依赖
        └── README.md          # 项目说明(可选)
        ```
        
        **requirements.txt 内容:**
        ```
        streamlit
        plotly
        numpy
        scipy
        pandas
        streamlit-option-menu
        streamlit-plotly-events
        ```
        """)
    
    with st.expander("🐙 第二步: 上传到GitHub"):
        st.markdown("""
        **如果你还没有GitHub账户:**
        1. 访问 https://github.com 注册账户
        2. 创建新的仓库 (Repository)
        3. 仓库名称可以是: `wifi-signal-teaching-platform`
        
        **上传代码:**
        1. 在GitHub创建新仓库
        2. 将你的 `app.py` 和 `requirements.txt` 上传到仓库
        3. 确保仓库是 **Public** (公开的)
        
        **或者使用Git命令:**
        ```bash
        git init
        git add .
        git commit -m "Initial commit"
        git remote add origin https://github.com/your-username/your-repo.git
        git push -u origin main
        ```
        """)
    
    with st.expander("☁️ 第三步: 部署到Streamlit Cloud"):
        st.markdown("""
        **部署步骤:**
        1. 访问 https://share.streamlit.io
        2. 使用GitHub账户登录
        3. 点击 **"New app"**
        4. 选择你的GitHub仓库
        5. 设置参数:
           - **Branch**: main
           - **Main file path**: app.py
           - **App URL**: 自定义网址(可选)
        6. 点击 **"Deploy!"**
        
        **🎉 部署完成后:**
        - 获得类似 `https://your-app-name.streamlit.app` 的网址
        - 可以分享给任何人访问
        - 每次GitHub更新代码，网站自动更新
        """)
    
    # 其他发布选项
    st.markdown("---")
    st.markdown("## 🔧 其他发布选项")
    
    tab1, tab2, tab3 = st.tabs(["💻 本地网络", "🏠 家用服务器", "☁️ 云服务器"])
    
    with tab1:
        st.markdown("""
        ### 💻 局域网内访问
        **适合:** 课堂教学、内网演示
        
        **步骤:**
        1. 启动应用: `streamlit run app.py --server.port 8501`
        2. 查看网络IP: 通常显示为 `Network URL: http://192.168.x.x:8501`
        3. 局域网内其他设备访问这个地址
        
        **优点:** 完全免费，数据不出本地网络
        **缺点:** 只能局域网访问，需要保持电脑开机
        """)
    
    with tab2:
        st.markdown("""
        ### 🏠 家用服务器/NAS
        **适合:** 长期运行，家庭/小团队使用
        
        **方案1 - 树莓派:**
        1. 在树莓派上安装Python和依赖
        2. 配置开机自启动
        3. 路由器端口转发8501端口
        4. 申请DDNS动态域名
        
        **方案2 - 群晖NAS:**
        1. 启用Docker套件
        2. 部署Streamlit容器
        3. 配置反向代理
        
        **优点:** 完全控制，数据私有
        **缺点:** 需要技术配置，网络带宽限制
        """)
    
    with tab3:
        st.markdown("""
        ### ☁️ 云服务器部署
        **适合:** 生产环境，高可用需求
        
        **阿里云/腾讯云轻量应用服务器:**
        1. 购买轻量服务器(最低配置即可)
        2. 安装Python环境
        3. 上传代码并安装依赖
        4. 配置Nginx反向代理
        5. 申请SSL证书启用HTTPS
        
        **Docker部署:**
        ```dockerfile
        FROM python:3.9-slim
        COPY . /app
        WORKDIR /app
        RUN pip install -r requirements.txt
        EXPOSE 8501
        CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
        ```
        
        **优点:** 高可用，全球访问，专业部署
        **缺点:** 需要付费，需要运维知识
        """)
    
    # 成本对比
    st.markdown("---")
    st.markdown("### 💰 成本对比")
    
    cost_data = {
        "方案": ["Streamlit Cloud", "Heroku", "Railway", "阿里云轻量", "腾讯云轻量", "AWS EC2"],
        "月费用": ["免费", "免费额度", "$5/月", "¥24/月", "¥25/月", "$5-10/月"],
        "流量限制": ["无限制", "550小时/月", "无限制", "1TB/月", "1TB/月", "按流量计费"],
        "部署难度": ["⭐", "⭐⭐", "⭐", "⭐⭐⭐", "⭐⭐⭐", "⭐⭐⭐⭐"],
        "推荐指数": ["⭐⭐⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐", "⭐⭐⭐", "⭐⭐"]
    }
    
    cost_df = pd.DataFrame(cost_data)
    st.dataframe(cost_df, use_container_width=True)
    
    # 总结建议
    st.markdown("---")
    st.markdown("### 🎯 **总结建议**")
    
    st.success("""
    **🥇 最推荐: Streamlit Cloud**
    - 适合: 教学演示、学术项目、个人作品展示
    - 优势: 完全免费、零配置、一键部署
    - 限制: 需要代码公开在GitHub
    
    **⚡ 快速开始:**
    1. 上传代码到GitHub (5分钟)
    2. 在 share.streamlit.io 部署 (2分钟)
    3. 获得永久访问链接，可分享给全世界！
    """)
    
    st.info("""
    **💡 专业提示:**
    - 如果代码涉及敏感信息，可以考虑Heroku或云服务器
    - 对于教学用途，Streamlit Cloud是最佳选择
    - 想要自定义域名，可以升级到付费方案
    """)

# 底部信息
st.markdown("---")
st.markdown(f"""
<div style="text-align: center; color: #666;">
    <p>📡 {wifi_standard} WiFi信号处理教学平台 | 支持802.11a/b/n/ax多标准 | 交互式参数调节与HDL实现</p>
    <p>🎯 教学目标: 深入理解OFDM调制原理与WiFi物理层实现 | 当前标准: {wifi_standard}</p>
</div>
""", unsafe_allow_html=True)

# 更新TODO状态
if selected != "概览":
    st.sidebar.success(f"✅ 当前模块: {selected}")