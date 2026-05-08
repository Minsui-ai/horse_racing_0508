import os
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import logging

def setup_font():
    """Matplotlib 한글 폰트 설정 (폰트 파일 직접 지정)"""
    font_path = 'NanumGothic.ttf'
    if os.path.exists(font_path):
        font_prop = fm.FontProperties(fname=font_path)
        plt.rcParams['font.family'] = font_prop.get_name()
    
    plt.rcParams['axes.unicode_minus'] = False

def get_logger(name):
    """표준 로거 생성"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

def save_image(fig, filename):
    """시각화 이미지를 images 폴더에 저장"""
    os.makedirs('images', exist_ok=True)
    filepath = os.path.join('images', filename)
    fig.savefig(filepath, bbox_inches='tight')
    return filepath
