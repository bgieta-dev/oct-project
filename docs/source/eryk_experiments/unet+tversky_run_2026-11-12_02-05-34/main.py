import os
import logging
import shutil
import gc
import torch
from datetime import datetime
import openpyxl  # Dodany import do obsługi Excela

from train import train_model
from eval import evaluate_model
from activation_visualizer import generate_activation_maps
import config


def setup_logging(exp_dir):
    log_file = os.path.join(exp_dir, "experiment.log")

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    file_formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | "
        "%(name)s:%(funcName)s:%(lineno)d - %(message)s"
    )

    console_formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S"
    )

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(file_formatter)
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(console_formatter)
    console_handler.setLevel(logging.INFO)

    logging.basicConfig(
        level=logging.INFO,
        handlers=[file_handler, console_handler]
    )

    logging.captureWarnings(True)

    return log_file


def get_safe_model_name():
    return config.MODEL_NAME.replace("/", "_").replace(" ", "_")


def append_results_to_excel(metrics, timestamp, excel_path="tabela_wyniki.xlsx"):
    if not os.path.exists(excel_path):
        logging.warning(f"Plik {excel_path} nie istnieje. Pomijanie zapisu do Excela.")
        return

    try:
        wb = openpyxl.load_workbook(excel_path)
        ws = wb.active

        # Nagłówki z wiersza 2 w szablonie Excela
        headers = [ws.cell(row=2, column=c).value for c in range(1, ws.max_column + 1)]

        run_id = f"unet_run_{timestamp}"

        # Pobieranie wag klas oraz MRS z configu
        dyn_weights = getattr(config, "USE_DYNAMIC_WEIGHTS", getattr(config, "DYNAMIC_WEIGHTS", True))
        mrs_val = getattr(config, "MIN_REGION_SIZE", getattr(config, "MIN_SIZE", 0))

        row_data = {
            "eksperyment": run_id,                                              # Kolumna A
            "model": getattr(config, "MODEL_NAME", "Unet"),                     # Kolumna B
            "enkoder": getattr(config, "ENCODER_NAME", "ResNet34"),             # Kolumna C
            "wagi startowe": getattr(config, "ENCODER_WEIGHTS", "ImageNet"),     # Kolumna D
            "wagi klas (IRF,SRF,PED,BG)": "dynamic" if dyn_weights else "static", # Kolumna E
            "wejście": "2.5D" if getattr(config, "USE_25D", False) else "2D",   # Kolumna F
            "IN_CH": getattr(config, "IN_CHANNELS", 1),                         # Kolumna G (IN_CH)
            "funkcja strat": "Dice+BCE",                                        # Kolumna H
            "Batch ": f"{getattr(config, 'BATCH_SIZE', 32)}/{getattr(config, 'ACCUMULATION_STEPS', 1)}", # Kolumna I
            "CLAHE": getattr(config, "USE_CLAHE", False),                       # Kolumna J
            "TTA": getattr(config, "USE_TTA", False),                           # Kolumna K
            "MRS": mrs_val,                                                     # Kolumna L
            
            # Metryki globalne (Kolumny L-O)
            "mIoU": metrics.get("mIoU"),
            "mDice": metrics.get("mDice"),
            "mHD95": metrics.get("mHD95"),
            "mASD": metrics.get("mASD"),
            
            # IRF (Klasa 1 - Kolumny P-S)
            "IRF_IoU": metrics["class_ious"].get(1),
            "IRF_Dice": metrics["class_dices"].get(1),
            "IRF_HD95": metrics["class_hd95"].get(1),
            "IRF_ASD": metrics["class_asd"].get(1),
            
            # SRF (Klasa 2 - Kolumny T-W)
            "SRF_IoU": metrics["class_ious"].get(2),
            "SRF_Dice": metrics["class_dices"].get(2),
            "SRF_HD95": metrics["class_hd95"].get(2),
            "SRF_ASD": metrics["class_asd"].get(2),
            
            # PED (Klasa 3 - Kolumny X-AA)
            "PED_IoU": metrics["class_ious"].get(3),
            "PED_Dice": metrics["class_dices"].get(3),
            "PED_HD95": metrics["class_hd95"].get(3),
            "PED_ASD": metrics["class_asd"].get(3),
        }

        # Wyszukanie pierwszego wolnego wiersza (od wiersza 3)
        target_row = ws.max_row + 1
        for r in range(3, ws.max_row + 1):
            # Jeśli w danym wierszu brakuje identyfikatora lub mIoU, nadpisujemy ten wiersz
            if ws.cell(row=r, column=1).value is None or ws.cell(row=r, column=12).value is None:
                target_row = r
                break

        # Zapis danych zgodnie z indeksami nagłówków
        for col_idx, h in enumerate(headers, start=1):
            if h in row_data and row_data[h] is not None:
                ws.cell(row=target_row, column=col_idx, value=row_data[h])

        wb.save(excel_path)
        logging.info(f"Pomyślnie dopisano wyniki ({run_id}) do wiersza {target_row} w {excel_path}")

    except Exception as e:
        logging.error(f"Błąd podczas zapisu do Excela: {e}")


def main():
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    model_name = get_safe_model_name()

    exp_dir = os.path.abspath(
        f"experiments/{model_name}_run_{timestamp}"
    )

    os.makedirs(exp_dir, exist_ok=True)

    setup_logging(exp_dir)

    logging.info(f"Pipeline started. Results directory: {exp_dir}")
    logging.info(f"Model used: {config.MODEL_NAME}")

    if hasattr(config, "ENCODER_NAME"):
        logging.info(f"Encoder: {config.ENCODER_NAME}")

    if hasattr(config, "ENCODER_WEIGHTS"):
        logging.info(f"Encoder weights: {config.ENCODER_WEIGHTS}")

    logging.info(
        f"Input channels: {getattr(config, 'IN_CHANNELS', 'N/A')}"
    )

    logging.info(
        f"Number of classes: {getattr(config, 'NUM_CLASSES', config.NUM_LABELS)}"
    )

    logging.info(
        f"Training config -> "
        f"Batch size: {config.BATCH_SIZE}, "
        f"Accumulation: {config.ACCUMULATION_STEPS}, "
        f"Effective batch: {config.BATCH_SIZE * config.ACCUMULATION_STEPS}"
    )

    logging.info(
        f"Device: "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
    )

    if torch.cuda.is_available():
        logging.info(
            f"GPU Memory: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    best_model_name = "best_model.pth"

    logging.info("--- TRAINING ---")

    train_model(
        epochs=config.EPOCHS,
        save_path=best_model_name,
        output_dir=exp_dir
    )

    if os.path.exists(best_model_name):
        shutil.copy(
            best_model_name,
            os.path.join(exp_dir, best_model_name)
        )

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logging.info("--- EVALUATION ---")

    metrics = evaluate_model(
        model_path=best_model_name,
        output_dir=exp_dir
    )

    logging.info(
        f"Final mIoU: {metrics['mIoU']:.4f} | "
        f"Final mDice: {metrics['mDice']:.4f}"
    )

    logging.info(
        f"Final mHD95: {metrics['mHD95']:.4f} | "
        f"Final mASD: {metrics['mASD']:.4f}"
    )

    for c in [1, 2, 3]:
        name = config.CLASS_NAMES[c]
        iou = metrics["class_ious"][c]
        dice = metrics["class_dices"][c]
        hd = metrics["class_hd95"][c]
        asd_val = metrics["class_asd"][c]  
        avg_reg_gt = metrics["class_avg_regions_gt"][c]
        avg_reg_pred = metrics["class_avg_regions_pred"][c]
        bp = metrics["class_boundary_precision"][c]
        area = metrics["class_avg_pixel_area"][c]

        logging.info(
            f"Class {c} ({name}) | "
            f"IoU: {iou:.4f} | "
            f"Dice: {dice:.4f} | "
            f"HD95: {hd:.4f} | "
            f"ASD: {asd_val:.4f}"  
        )

        logging.info(
            f"  Regions GT/Pred: {avg_reg_gt:.1f}/{avg_reg_pred:.1f} | "
            f"BP: {bp:.4f} | "
            f"Avg Area: {area:.1f} px"
        )

    # Zapis wyników do pliku Excela po zakończeniu logowania
    append_results_to_excel(metrics, timestamp=timestamp, excel_path="tabela_wyniki.xlsx")

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logging.info("--- ACTIVATION MAPS ---")

    generate_activation_maps(
        model_path=best_model_name,
        output_dir=os.path.join(exp_dir, "activation_maps")
    )

    files_to_archive = [
        "README.md",
        "plan.md",
        "train.py",
        "eval.py",
        "main.py",
        "dataset.py",
        "config.py",
        "utils.py",
        "activation_visualizer.py",
        "test_patients.txt"
    ]

    for file_name in files_to_archive:
        if os.path.exists(file_name):
            shutil.copy(
                file_name,
                os.path.join(exp_dir, file_name)
            )

    logging.info("Pipeline finished.")


if __name__ == "__main__":
    main()