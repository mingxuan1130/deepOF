import numpy as np
import pandas as pd

def data_detection(df):
    """
    对逐笔数据进行预览基本的数据质量检查
    """
    print("=====================数据预览=================")
    print(df.head())

    print("转化时间列...")
    df['ts'] = pd.to_datetime(df['date_time'].astype(str), format='%Y%m%d%H%M%S%f')

    print("数据基本信息")
    for symbol in df.symbol.unique():
        unique_date = df[df.symbol == symbol]['ts'].dt.date.unique()
        print(f"合约 {symbol} 涉及的交易日从:{unique_date.min()} 到 {unique_date.max()}，共计 {len(unique_date)} 天")

    print("=====================数据质量检查=================")
    print(f'数据有{df.isnull().sum()} 个缺失值')

    detect_col = [col for col in df.columns if col not in ['date_time', 'symbol']]
    df_detect = df[detect_col]

    duplicate_mask = (df_detect.diff() == 0).all(axis=1)
    duplicate_rows = df_detect[duplicate_mask]

    print(f"发现 {len(duplicate_rows)} 行与前一行的所有列值完全相同")

    print(f"发现 {len(df[df['ask_price_1'] < df['bid_price_1']])} 行存在 ask_price_1 < bid_price_1 的情况")

    # 推断最小tick 
    def infer_min_tick(prices):
        diffs = np.diff(np.sort(np.unique(prices)))
        diffs = diffs[diffs > 0]
        if len(diffs) == 0:
            return 1.0  
        return np.min(diffs)

    tick = infer_min_tick(df['bid_price_1'].to_numpy())
    print(f"推断的最小tick={round(tick,4)}")

    print("数据质量检查完成。")
