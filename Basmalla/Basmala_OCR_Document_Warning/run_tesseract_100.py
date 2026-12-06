from src.utils.benchmark_runner import run_single_engine_benchmark

if __name__ == "__main__":
    run_single_engine_benchmark(
        display_name="Tesseract",
        engine_key="tesseract",
        engine_config={"lang": "eng", "config": "--oem 3 --psm 6"},
    )