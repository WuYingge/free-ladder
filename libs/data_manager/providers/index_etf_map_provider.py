from __future__ import annotations
from typing import override
from typing_extensions import Self
import pandas as pd
from config import DataPath
from data_manager.providers.base_provider import BaseProvider


class _IndexEtfMapProvider(BaseProvider):
    """指数代码 → 代表 ETF 映射 Provider（独立关联表，主键 index_symbol）。

    从 data/const/index_etf_map.csv 加载，提供：
    - get_etf(index_symbol): 获取该指数对应的代表 ETF symbol（"" 表示无对应 ETF）
    - get_etf_name(index_symbol): 获取代表 ETF 名称
    - get_index_name(index_symbol): 获取指数名称
    - get_candidates(index_symbol): 获取该指数所有候选 ETF（按成交额降序）
    - get_index(etf_symbol): 反向查询，返回该 ETF 跟踪的指数 symbol
    - get_all_index_symbols() / get_all_etf_symbols(): 全量列表
    - has_etf(index_symbol): 是否配置了 ETF
    - mapping(): 返回 {index_symbol: etf_symbol} 完整映射（含 "" 值）
    - to_dataframe(): 返回完整映射表 DataFrame

    与 ETF_INDEX_MAP 的区别：ETF_INDEX_MAP 是「跟踪指数名称 → ETF」，服务于 ETF 池选样；
    本表是「指数代码 → ETF」，允许缺失，供指数信号与 ETF 执行之间建立可校验的关联。
    """

    @override
    def init(self) -> None:
        self._etf_map: dict[str, str] = {}
        self._etf_name_map: dict[str, str] = {}
        self._index_name_map: dict[str, str] = {}
        self._candidates_map: dict[str, list[str]] = {}
        self._etf_index_map: dict[str, list[str]] = {}  # etf symbol → index symbols 反向映射
        self._index_symbols: list[str] = []
        self._initialize()

    @override
    @classmethod
    def get_instance(cls) -> Self:
        return cls()

    def _initialize(self) -> None:
        path = DataPath.INDEX_ETF_MAP_CSV
        try:
            df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
        except FileNotFoundError:
            # 文件尚未生成时返回空映射
            return
        except Exception:
            return

        if df.empty:
            return

        # 标准化列名
        df.columns = df.columns.str.strip().str.lstrip("\ufeff")
        if "index_symbol" not in df.columns:
            return

        for _, row in df.iterrows():
            index_symbol = str(row["index_symbol"]).strip()
            if not index_symbol:
                continue
            self._index_symbols.append(index_symbol)

            index_name = str(row.get("index_name", "")).strip()
            if index_name and index_name != "nan":
                self._index_name_map[index_symbol] = index_name

            etf_symbol = str(row.get("etf_symbol", "")).strip()
            if etf_symbol and etf_symbol != "nan":
                self._etf_map[index_symbol] = etf_symbol
                self._etf_index_map.setdefault(etf_symbol, []).append(index_symbol)
                etf_name = str(row.get("etf_name", "")).strip()
                if etf_name and etf_name != "nan":
                    self._etf_name_map[index_symbol] = etf_name

            raw_candidates = str(row.get("candidates", "")).strip()
            if raw_candidates and raw_candidates != "nan":
                self._candidates_map[index_symbol] = [
                    s.strip() for s in raw_candidates.split(",") if s.strip()
                ]

        self._index_symbols = sorted(self._index_symbols)

    def get_etf(self, index_symbol: str) -> str:
        """获取指数对应的代表 ETF symbol（无对应 ETF 时返回空字符串）。"""
        return self._etf_map.get(str(index_symbol).strip(), "")

    def get_etf_name(self, index_symbol: str) -> str:
        """获取指数对应的代表 ETF 名称（无对应 ETF 时返回空字符串）。"""
        return self._etf_name_map.get(str(index_symbol).strip(), "")

    def get_index_name(self, index_symbol: str) -> str:
        """获取指数名称。"""
        return self._index_name_map.get(str(index_symbol).strip(), "")

    def get_candidates(self, index_symbol: str) -> list[str]:
        """获取指数对应的候选 ETF 列表（按成交额降序，可能是空列表）。"""
        return self._candidates_map.get(str(index_symbol).strip(), [])

    def get_index(self, etf_symbol: str) -> str:
        """反向查询：返回该 ETF 跟踪的首个指数 symbol（未登记时返回空字符串）。

        多个指数可共用同一只 ETF（如 000922 中证红利 与 H00922 中红收益），
        此时返回 CSV 中首次出现的那个；完整列表用 get_indices()。
        """
        indices = self._etf_index_map.get(str(etf_symbol).strip(), [])
        return indices[0] if indices else ""

    def get_indices(self, etf_symbol: str) -> list[str]:
        """反向查询：返回该 ETF 关联的全部指数 symbol（保持 CSV 顺序）。"""
        return list(self._etf_index_map.get(str(etf_symbol).strip(), []))

    def get_etfs_for_indices(self, index_symbols: list[str]) -> list[str]:
        """批量查询多个指数的代表 ETF，保持输入顺序（缺失位置为空字符串）。"""
        return [self._etf_map.get(str(s).strip(), "") for s in index_symbols]

    def has_etf(self, index_symbol: str) -> bool:
        """该指数是否配置了代表 ETF。"""
        return bool(self._etf_map.get(str(index_symbol).strip(), ""))

    def get_all_index_symbols(self) -> list[str]:
        """获取全部指数 symbol（按字母序）。"""
        return list(self._index_symbols)

    def get_all_etf_symbols(self) -> list[str]:
        """获取全部代表 ETF symbol（按指数 symbol 顺序，跳过缺失）。"""
        return [etf for idx in self._index_symbols if (etf := self._etf_map.get(idx, ""))]

    def mapping(self) -> dict[str, str]:
        """返回 {index_symbol: etf_symbol} 完整映射（无对应 ETF 的值为空字符串）。"""
        return {idx: self._etf_map.get(idx, "") for idx in self._index_symbols}

    def to_dataframe(self) -> pd.DataFrame:
        """返回完整映射表 DataFrame。"""
        path = DataPath.INDEX_ETF_MAP_CSV
        try:
            return pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
        except Exception:
            return pd.DataFrame()

    def reload(self) -> None:
        """从 CSV 重新加载映射（关联表被重建后调用，避免单例缓存过期）。"""
        self.init()


INDEX_ETF_MAP = _IndexEtfMapProvider.get_instance()
