from src.utils.benchmark_runner import run_single_engine_benchmark

if __name__ == "__main__":
    run_single_engine_benchmark(
        display_name="EasyOCR",
        engine_key="easy",
        engine_config={"lang": ["en"], "gpu": False, "verbose": False},
    )