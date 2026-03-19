import sys
import ctypes

# Выводим пути, где Python ищет DLL
print("=== PATH для поиска библиотек ===")
for path in sys.path:
    print(path)

print("\n=== Попытка загрузить c10.dll с деталями ===")
try:
    # Путь к вашей библиотеке
    dll_path = r"E:\deep_learning_projects\.venv\Lib\site-packages\torch\lib\c10.dll"
    handle = ctypes.CDLL(dll_path)
    print("✅ Успешно загружено!")
except OSError as e:
    print(f"❌ Ошибка: {e}")
    # На Windows 11 можно получить больше инфы:
    if hasattr(ctypes, 'get_last_error'):
        print(f"Код ошибки Windows: {ctypes.get_last_error()}")