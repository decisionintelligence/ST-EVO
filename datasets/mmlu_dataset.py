from pathlib import Path
import pandas as pd
from typing import Union, List, Literal, Any, Dict
import numpy as np
from abc import ABC

class MMLUDataset(ABC):
    def __init__(self,
        split: Union[Literal['dev'], Literal['val'], Literal['test']],
        data_path: Path | None = None,
        ) -> None:

        self._split = split

        if data_path is None:
            from datasets.MMLU.download import DATA_PATH, download
            data_path = DATA_PATH / split
            if not data_path.exists():
                download(split)
        self._total_df: pd.DataFrame = self._load_data(data_path)

    @staticmethod
    def get_domain() -> str:
        return 'mmlu'

    @staticmethod
    def _load_data(
        data_path: Path,
        ) -> pd.DataFrame:

        rng = np.random.default_rng(888)

        csv_paths = [data_path] if data_path.is_file() else sorted(data_path.glob("*.csv"))
        if not csv_paths:
            raise FileNotFoundError(f"No MMLU CSV files in {data_path}")

        names = ['question', 'A', 'B', 'C', 'D', 'correct_answer']

        total_df = pd.concat(
            (pd.read_csv(path, header=None, names=names, encoding='utf-8',
                         dtype=str, keep_default_na=False) for path in csv_paths),
            ignore_index=True,
        )

        # Pseudorandom shuffle
        total_df = total_df.reindex(rng.permutation(total_df.index))

        return total_df

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return len(self._total_df)

    def __getitem__(self, index: int) -> pd.DataFrame:
        record = self._total_df.iloc[index]
        assert isinstance(record, pd.DataFrame) or isinstance(record, pd.Series)
        return record

    @staticmethod
    def record_to_input(record: pd.DataFrame) -> Dict[str, Any]:
        demo_question = (
            f"{record['question']}\n"
            f"Option A: {record['A']}\n"
            f"Option B: {record['B']}\n"
            f"Option C: {record['C']}\n"
            f"Option D: {record['D']}\n"
            )
        input_dict = {"task": demo_question}
        return input_dict

    @staticmethod
    def postprocess_answer(answer: Union[str, List[str]]) -> str:
        if isinstance(answer, list):
            if len(answer) > 0:
                answer = answer[0]
            else:
                answer = ""
        if not isinstance(answer, str):
            raise Exception("Expected string")
        if len(answer) > 0:
            ans_pos = answer.find("answer is")
            if ans_pos != -1:
                answer = answer[ans_pos+len("answer is"):].strip(":").strip().strip("Option").strip()
            answer = answer[:1]
        return answer

    @staticmethod
    def record_to_target_answer(record: pd.DataFrame) -> str:
        correct_answer = record['correct_answer']
        assert isinstance(correct_answer, str), (
            f"String expected but got {correct_answer} "
            f"of type {type(correct_answer)} (2)" \
            f" record={record}")
        return correct_answer
