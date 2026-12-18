"""Проверка strategy.py. По умолчанию программа только читает исходный код."""
import argparse
import ast
from contextlib import closing
import io
import json
from pathlib import Path
import re
import sys
import tokenize
from zipfile import ZipFile

MAX_SOURCE = 2 * 1024**2
_IMPORTS = {"numpy", "space_bandits", "torch", "razdel", "re"}
_HERE = Path(__file__).resolve().parent


def _static_reason(data):
    """Bound parsing costs. No AST result is a security or runtime verdict."""
    try:
        # Match Python's interpretation of the original bytes, including BOM and
        # coding cookie. Never look up or invoke codecs chosen by the author.
        text = data.decode("utf-8-sig")
        for line in text.split("\n", 2)[:2]:
            if line.lstrip().startswith("#"):
                encoding = re.search(r"coding[:=]\s*([-\w.]+)", line)
                if encoding and encoding[1].lower().replace("_","-") not in {"utf8", "utf-8"}:
                    return "Укажите UTF-8 в объявлении кодировки файла."
        depth = 0
        for i, t in enumerate(tokenize.generate_tokens(io.StringIO(text).readline)):
            if t.type == tokenize.OP:
                depth += int(t.string in "([{") - int(t.string in ")]}")
            if i > 200_000 or depth > 100:
                return "Слишком сложная структура исходника. Упростите вложенность или представление чисел."
        tree = ast.parse(text)
    except UnicodeDecodeError:
        return "Сохраните файл в UTF-8."
    except (SyntaxError, ValueError, RecursionError, tokenize.TokenError) as exc:
        line = getattr(exc, "lineno", None)
        return ("Ошибка синтаксиса Python" + (f" в строке {line}" if line else "") +
                ". Проверьте код и вложенность.")

    if not (ast.get_docstring(tree, clean=False) or "").strip():
        return "В начале файла добавьте обоснование стратегии в тройных кавычках."
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = ["" if node.level else node.module or ""]
        else:
            if isinstance(node, ast.Name) and node.id in {"__import__", "eval", "exec", "compile", "open"}:
                return f"Строка {node.lineno}. Динамическая загрузка кода и файловый ввод-вывод недоступны."
            continue
        if any(m.split(".")[0] not in _IMPORTS for m in modules):
            return f"Строка {node.lineno}. Разрешены только numpy, space_bandits, torch, razdel и re."
    for name, arity in (("init", 1), ("act", 2)):
        defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name == name]
        if len(defs) != 1 or not isinstance(defs[0], ast.FunctionDef):
            return f"Нужна одна обычная функция {name} на верхнем уровне файла."
        args = defs[0].args
        n = len(args.posonlyargs) + len(args.args)
        if (arity < n-len(args.defaults) or arity > n and not args.vararg
                or any(default is None for default in args.kw_defaults)):
            return f"Проверьте параметры {name}. Требуется init(meta) и act(obs, state)."
    return ""


def check(source: bytes) -> str:
    if not isinstance(source, bytes) or not 0 < len(source) <= MAX_SOURCE:
        return "Нужен непустой strategy.py размером до 2 МиБ."
    return _static_reason(source)


def _first_example():
    day = _HERE / "train/train-01.zip"
    if not (_HERE / "read_market.py").is_file() and (_HERE.parent / "read_market.py").is_file():
        # Direct execution from the project checkout, outside the released kit.
        sys.path.insert(0, str(_HERE.parent))
        day = _HERE.parent / "runs/v3_1/tagged/train-01.zip"
    if not day.is_file():
        raise ValueError("Для примера нужен учебный день train/train-01.zip рядом с программой.")
    from read_market import transitions
    with ZipFile(day) as archive:
        meta = json.loads(archive.read("train-01/context/meta.json"))
    with closing(transitions(day, "context")) as steps:
        obs, _, _, _ = next(steps)
    if obs["step"] != 0 or obs["session_id"] != meta["session_id"]:
        raise ValueError("Проверьте первое наблюдение train-01.")
    return meta, obs


def _plain(value):
    if type(value) is dict:
        return all(type(key) is str and _plain(item) for key, item in value.items())
    if type(value) is list:
        return all(_plain(item) for item in value)
    return type(value) in (str, int, float, bool) or value is None


def _encode(value, name, limit_kib):
    try:
        if not _plain(value):
            raise TypeError
        data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    except (TypeError, ValueError, RecursionError):
        raise ValueError(f"{name} не помещается в формат JSON. Используйте словари со строковыми "
                         "ключами, списки, строки, конечные числа Python, bool или None.") from None
    if len(data) > limit_kib * 1024:
        raise ValueError(f"{name} занимает {len(data)} байт. Лимит {limit_kib} КиБ.")
    return data


def _command(cmd, symbols, max_order):
    if type(cmd) is not dict:
        raise ValueError("Команда должна быть словарём.")
    kind = cmd.get("type")
    if kind == "NOOP" and len(cmd) == 1:
        return
    if kind == "CANCEL" and cmd.keys() == {"type", "order_id"}:
        oid = cmd["order_id"]
        if type(oid) is str and 0 < len(oid) <= 128 and oid.isprintable():
            return
        raise ValueError("Для отмены укажите строковый order_id из open_orders.")
    if kind == "PLACE" and cmd.keys() == {"type", "symbol", "side", "qty_lots", "price_ticks", "tif"}:
        if type(cmd["symbol"]) is not str or cmd["symbol"] not in symbols:
            raise ValueError("Проверьте тикер в поле symbol.")
        if cmd["side"] not in ("BUY", "SELL") or cmd["tif"] not in ("DAY", "IOC"):
            raise ValueError("Для PLACE выберите side BUY или SELL и tif DAY или IOC.")
        if type(cmd["qty_lots"]) is not int or not 1 <= cmd["qty_lots"] <= max_order:
            raise ValueError(f"qty_lots должно быть целым числом от 1 до {max_order}.")
        if type(cmd["price_ticks"]) is not int or not 0 < cmd["price_ticks"] < 2**63:
            raise ValueError("price_ticks должно быть положительным целым числом тиков.")
        return
    raise ValueError("Проверьте тип и набор полей команды NOOP, PLACE или CANCEL.")


def _run_example(source, meta, obs):
    """Run only the user's explicitly selected local file. This is not a sandbox."""
    symbols, max_order = set(meta["instruments"]), meta["max_order"]
    namespace = {"__name__": "strategy"}
    exec(compile(source.decode("utf-8-sig"), "strategy.py", "exec"), namespace)
    state = namespace["init"](meta)
    # Match the JSON round trip between init and the first call to act.
    state = json.loads(_encode(state, "Память после init", 256))
    result = namespace["act"](obs, state)
    if type(result) is not tuple or len(result) != 2:
        raise ValueError("Верните из act пару (команда, память).")
    command, state = result
    data = _encode(command, "Команда", 1)
    _command(command, symbols, max_order)
    _encode(state, "Память после act", 256)
    return data.decode()


def _read_source(path):
    if path.is_dir():
        path = path / "strategy.py"
    if path.name != "strategy.py":
        raise ValueError("Укажите файл strategy.py или папку с этим файлом.")
    with path.open("rb") as f:
        source = f.read(MAX_SOURCE + 1)
    reason = check(source)
    if reason:
        raise ValueError(reason)
    return source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path, nargs="?", metavar="путь",
                        default=Path("strategy.py") if Path("strategy.py").is_file() else Path("template"),
                        help="Файл strategy.py или папка с ним. Заключите путь с пробелами в кавычки.")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--run-example", action="store_true",
                         help="Вызвать init и act на первом наблюдении train-01. Запускайте только "
                              "свой код, он выполняется с вашими правами на этом компьютере.")
    args, extra = parser.parse_known_args(argv)
    try:
        if extra or (not args.input.is_dir() and args.input.name != "strategy.py"):
            if not (_HERE / "filenames.py").is_file():
                parser.error("Укажите файл strategy.py или папку с ним. Список параметров в --help.")
            if __package__:
                from . import filenames
            else:
                import filenames
            source = filenames.organizer_input(parser, options, argv, _read_source, check)
        else:
            source = _read_source(args.input)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    if not args.run_example:
        print("Формат проверен. Код стратегии не запускался.")
        return
    print("Запускайте только свой код. Программа выполнит его с вашими правами.", flush=True)
    try:
        meta, obs = _first_example()
        command = _run_example(source, meta, obs)
    except (Exception, SystemExit) as exc:
        raise SystemExit(f"Пример не пройден. {type(exc).__name__} · {exc}") from None
    print("Шаг 0 · train-01 · context")
    print("Команда", command)


if __name__ == "__main__":
    # Redirected Windows output may use a legacy code page, even for Unicode file names.
    sys.stdout.reconfigure(errors="backslashreplace")
    main()
