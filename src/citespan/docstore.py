"""元文書の全文を置く場所.

**ここが原文の正本。** Qdrant に入っているのはチャンクの索引でしかないので、
コレクションは消して作り直せるが、ここを失うと引用の位置が指す先が無くなる。

保存の形式は 1 文書 1 JSON。データベースを使わないのは、原文を後から
`grep` したり手で開いたりできるほうが、この用途では扱いやすいため。
"""

import json
from pathlib import Path

from citespan.models import Document


def _validate_doc_id(doc_id: str) -> str:
    """文書 ID がファイル名として安全か確かめる.

    ID はそのままファイル名になるので、外から来た値がディレクトリを
    遡らないことをここで保証する。

    Args:
        doc_id: 検査する文書 ID。

    Returns:
        そのままの `doc_id`。

    Raises:
        ValueError: 空、`.`／`..`、区切り文字や制御文字を含む場合。
    """
    if not doc_id or doc_id in {".", ".."}:
        raise ValueError(f"文書 ID が空か、ディレクトリを指しています: {doc_id!r}")
    if "/" in doc_id or "\\" in doc_id or "\x00" in doc_id:
        raise ValueError(f"文書 ID にパス区切りを含められません: {doc_id!r}")
    return doc_id


class DocumentStore:
    """元文書を読み書きする."""

    def __init__(self, root: Path) -> None:
        """保存先を決める.

        Args:
            root: JSON を置くディレクトリ。無ければ作る。
        """
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, doc_id: str) -> Path:
        return self.root / f"{_validate_doc_id(doc_id)}.json"

    def save(self, doc: Document) -> None:
        """文書を保存する（同じ ID があれば上書き）."""
        self._path(doc.doc_id).write_text(doc.model_dump_json(indent=2), encoding="utf-8")

    def load(self, doc_id: str) -> Document:
        """文書を読む.

        Raises:
            FileNotFoundError: その ID の文書が無い場合。
        """
        path = self._path(doc_id)
        if not path.exists():
            raise FileNotFoundError(f"文書が見つかりません: {doc_id}")
        return Document.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def exists(self, doc_id: str) -> bool:
        """その ID の文書があるか."""
        return self._path(doc_id).exists()

    def list_ids(self) -> list[str]:
        """保存されている文書 ID を名前順で返す."""
        return sorted(p.stem for p in self.root.glob("*.json"))

    def delete(self, doc_id: str) -> None:
        """文書を消す。無ければ何もしない."""
        self._path(doc_id).unlink(missing_ok=True)
