# utils/bitstream_intervals.py
# -*- coding: utf-8 -*-

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Union
import pandas as pd


Interval = Tuple[int, int]
IntervalsByStream = Dict[Union[int, str], List[Interval]]
SparsityByStream = Dict[Union[int, str], float]


@dataclass
class BitstreamIntervals:
    """
    从 CSV 提取 bitstream 的 1-run intervals，并统计稀疏度/画图。

    你的 CSV 语义：
      - 每一列 = 一个 bitstream
      - 第 k 行 = 所有 bitstream 的第 k 个 bit 值（k 从 0 开始）
      - 行顺序已经是 bit index 低位->高位
      - 可能每行末尾带逗号 => 读入后会多一列全 NaN（load_csv 会自动清理）

    支持：
      - header=None（无表头）：stream id 用列号 int 表示
      - header='infer'（有表头）：stream id 用列名 str 表示
    """
    df: Optional[pd.DataFrame] = None

    def load_csv(
        self,
        csv_path: str,
        has_header: bool = False,
        sep: str = ",",
        engine: str = "python",
        **read_csv_kwargs
    ) -> pd.DataFrame:
        """
        读取 CSV 并缓存到 self.df

        Args:
            csv_path: 路径
            has_header: CSV 是否有表头（列名）
            sep/engine: pandas 读入参数
        """
        header = "infer" if has_header else None
        self.df = pd.read_csv(
            csv_path,
            header=header,
            sep=sep,
            engine=engine,
            **read_csv_kwargs
        )
        # ✅ 丢掉“行末尾逗号”导致的全空列
        self.df = self.df.dropna(axis=1, how="all")
        return self.df

    @staticmethod
    def _normalize_bit(v) -> Optional[int]:
        """
        把单元格值归一化成 0/1。
        返回 None 表示跳过（空值）
        """
        if pd.isna(v):
            return None
        if isinstance(v, str):
            s = v.strip()
            if s == "":
                return None
            try:
                return 1 if int(float(s)) != 0 else 0
            except Exception as e:
                raise ValueError(f"无法解析 bit 值: {v}") from e
        try:
            return 1 if int(v) != 0 else 0
        except Exception as e:
            raise ValueError(f"无法解析 bit 值: {v}") from e

    @staticmethod
    def find_intervals(bits: List[int]) -> List[Interval]:
        """
        输入 0/1 list，返回所有连续 1-run 区间 [start,end]（inclusive）
        """
        intervals: List[Interval] = []
        in_run = False
        start = 0
        for i, b in enumerate(bits):
            if b == 1 and not in_run:
                in_run = True
                start = i
            elif b == 0 and in_run:
                intervals.append((start, i - 1))
                in_run = False
        if in_run:
            intervals.append((start, len(bits) - 1))
        return intervals

    def extract_intervals(self) -> IntervalsByStream:
        """
        对 self.df 的每一列提取 intervals。

        Returns:
            dict: {stream_id_or_name: [(start,end), ...]}
        """
        if self.df is None:
            raise RuntimeError("df is None. call load_csv() first.")

        res: IntervalsByStream = {}

        for col_id in self.df.columns:
            col = self.df[col_id]
            bits: List[int] = []
            for v in col:
                nb = self._normalize_bit(v)
                if nb is None:
                    continue
                bits.append(nb)

            res[col_id] = self.find_intervals(bits)

        return res

    # ---------------------------
    # 新增：按列统计稀疏度(bit1比例)
    # ---------------------------
    def compute_sparsity(self) -> SparsityByStream:
        """
        统计每列(bitstream)的稀疏度：bit1 的比例 (= ones / total_bits)。

        Returns:
            dict: {stream_id_or_name: sparsity_ratio}
        """
        if self.df is None:
            raise RuntimeError("df is None. call load_csv() first.")

        sparsity: SparsityByStream = {}
        for col_id in self.df.columns:
            col = self.df[col_id]
            ones = 0
            total = 0
            for v in col:
                nb = self._normalize_bit(v)
                if nb is None:
                    continue
                total += 1
                ones += nb
            sparsity[col_id] = (ones / total) if total > 0 else 0.0

        return sparsity

    def save_sparsity_csv(self, sparsity: SparsityByStream, out_path: str):
        """
        保存稀疏度结果到 CSV： stream, sparsity
        """
        rows = [{"stream": sid, "sparsity": sp} for sid, sp in sparsity.items()]
        pd.DataFrame(rows).to_csv(out_path, index=False)

    # ---------------------------
    # 新增：画稀疏度 bar 图（y 轴百分比）
    # ---------------------------
    def plot_sparsity(
        self,
        sparsity: Optional[SparsityByStream] = None,
        title: str = "Bitstream Sparsity (ratio of 1s)",
        figsize=(8, 4),
        sort_by_value: bool = False,
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        每个 bitstream 一个 bar，y 轴为百分比。

        Args:
            sparsity: 可直接传 compute_sparsity() 的结果；不传则内部现算
            title: 图标题
            figsize: 画布大小
            sort_by_value: 是否按稀疏度大小排序
            save_path: 如果给路径就保存图片
            show: 是否 plt.show()
        """
        if sparsity is None:
            sparsity = self.compute_sparsity()

        items = list(sparsity.items())
        if sort_by_value:
            items.sort(key=lambda x: x[1], reverse=True)

        labels = [str(k) for k, _ in items]
        values_pct = [v * 100.0 for _, v in items]

        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker

        fig, ax = plt.subplots(figsize=figsize)
        bars = ax.bar(range(len(values_pct)), values_pct, color="#4C72B0", edgecolor="#1F2D3D")

        ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
        ax.set_ylabel("Sparsity (% of 1s)", fontsize=13, fontweight="bold")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=11, fontweight="bold")

        # y 轴百分比显示 + 固定范围到 0~100%
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        for tick in ax.yaxis.get_major_ticks():
            tick.label1.set_fontweight("bold")
            tick.label1.set_fontsize(11)

        ax.grid(axis="y", linestyle="--", alpha=0.5)
        for spine in ax.spines.values():
            spine.set_linewidth(2)

        for bar, value in zip(bars, values_pct):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        fig.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300)
        if show:
            plt.show()
        else:
            plt.close()

    @staticmethod
    def to_flat_dataframe(res: IntervalsByStream) -> pd.DataFrame:
        """
        把 intervals 结果拍平成 DataFrame: stream,start,end
        """
        rows = []
        for sid, ivs in res.items():
            for s, e in ivs:
                rows.append({"stream": sid, "start": s, "end": e})
        return pd.DataFrame(rows)

    def save_intervals_csv(self, res: IntervalsByStream, out_path: str):
        """
        保存拍平后的 intervals 到 CSV
        """
        out_df = self.to_flat_dataframe(res)
        out_df.to_csv(out_path, index=False)

    # 便捷一条龙接口
    def run(
        self,
        csv_path: str,
        has_header: bool = False,
        intervals_out_path: Optional[str] = None,
        sparsity_out_path: Optional[str] = None,
        sparsity_plot_path: Optional[str] = None,
    ) -> Tuple[IntervalsByStream, SparsityByStream]:
        """
        load -> extract intervals / sparsity -> (optional save & plot)

        Returns:
            (intervals, sparsity)
        """
        self.load_csv(csv_path, has_header=has_header)
        intervals = self.extract_intervals()
        sparsity = self.compute_sparsity()

        if intervals_out_path:
            self.save_intervals_csv(intervals, intervals_out_path)
        if sparsity_out_path:
            self.save_sparsity_csv(sparsity, sparsity_out_path)
        if sparsity_plot_path:
            self.plot_sparsity(sparsity, save_path=sparsity_plot_path, show=False)

        return intervals, sparsity


if __name__ == '__main__':
    bi = BitstreamIntervals()

    # 无表头：每列一个 bitstream，用列号 0,1,2... 作为 stream id
    intervals, sparsity = bi.run(
        "scripts/cc_bitstreams.csv",
        has_header=False,
        intervals_out_path="scripts/intervals.csv",
        sparsity_out_path="results/sparsity.csv",
        sparsity_plot_path="results/sparsity.pdf",
    )
    # print(intervals)
    print("sparsity:", sparsity)

    # 有表头（列名是 CC__48, CC__49 ...）
    # intervals2, sparsity2 = bi.run("scripts/cc_bitstreams.csv", has_header=True)
    # print(intervals2["CC__48"])
    # print("sparsity2[CC__48] =", sparsity2["CC__48"])
