# run_inception_pytorch.py
# InlineSkateXPs

# === Thư viện chuẩn ===
import os, sys, gc, time

# === Thư viện bên ngoài ===
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score
)

# === Thư viện nội bộ (utils) ===
from utils.constants import UNIVARIATE_ARCHIVE_NAMES as ARCHIVE_NAMES
from utils.utils import (
    read_all_datasets,
    transform_labels,
    create_directory,
    run_length_xps,
    generate_results_csv, plot_loss_curve
)
from utils.loss import HybridLoss

# ====== Cấu hình chung ======
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.float32
torch.set_default_dtype(TORCH_DTYPE)
from classifiers import nne

# ====== Helper ======
def _make_ohe():
    try:
        return OneHotEncoder(sparse_output=False)
    except TypeError:
        return OneHotEncoder(sparse=False)

def _print_freq(name, y):
    u, c = np.unique(y, return_counts=True)
    print(f"[FREQ] {name}:")
    for ui, ci in zip(u, c):
        print(f"   Lớp {ui:>2} -> {ci} mẫu")
    print()

# ====== Chuẩn bị dữ liệu ======
def prepare_data(datasets_dict, dataset_name):
    """
    Trả về:
      x_train_3d, y_train_oh,
      x_val_3d,   y_val_oh,
      x_test_3d,  y_test_oh,
      y_true_test (int), nb_classes, y_true_train, y_true_val, enc_ohe
    """
    x_train = datasets_dict[dataset_name][0]
    y_train = datasets_dict[dataset_name][1]
    x_val   = datasets_dict[dataset_name][2]
    y_val   = datasets_dict[dataset_name][3]
    x_test  = datasets_dict[dataset_name][4]
    y_test  = datasets_dict[dataset_name][5]

    # Đảm bảo y là vector 1D
    y_train = np.asarray(y_train).ravel()
    y_val   = np.asarray(y_val).ravel()
    y_test  = np.asarray(y_test).ravel()

    # Số lớp (trước encode) – lấy trên hợp train/val/test (thông tin tham khảo)
    _ = len(np.unique(np.concatenate((y_train, y_val, y_test), axis=0)))

    # Chuẩn hoá nhãn về [0..K-1] cho cả 3 tập
    new_y_train, new_y_val, new_y_test, enc_label = transform_labels(y_train, y_val, y_test)

    # In mapping nhãn gốc -> index
    classes_ = np.array(enc_label.classes_)  # nhãn gốc theo thứ tự index 0..K-1
    print("\n" + "="*60)
    print("[MAP] Label mapping (index -> original):")
    for i, orig in enumerate(classes_):
        print(f"   {i:>2} -> {orig}")
    print("="*60 + "\n")

    # Lưu y int để tính metric sau này
    y_true_train = new_y_train.astype(np.int64)
    y_true_val   = new_y_val.astype(np.int64)
    y_true_test  = new_y_test.astype(np.int64)

    # Khóa thứ tự OHE: fit trên chính dải [0..K-1]
    K = int(max(y_true_train.max(initial=0), y_true_val.max(initial=0), y_true_test.max(initial=0))) + 1
    enc_ohe = _make_ohe()
    enc_ohe.fit(np.arange(K).reshape(-1, 1))
    print("[CHECK] OHE fitted với nhãn 0..K-1 cố định, không reorder.\n")

    y_train_oh = enc_ohe.transform(y_true_train.reshape(-1, 1))
    y_val_oh   = enc_ohe.transform(y_true_val.reshape(-1, 1))
    y_test_oh  = enc_ohe.transform(y_true_test.reshape(-1, 1))

    # Ép về 3D: (N, T, C) cho cả train/val/test
    def to_3d(x):
        x = np.asarray(x)
        if x.ndim == 2:
            return x.reshape((x.shape[0], x.shape[1], 1)).astype(np.float32)
        elif x.ndim == 3:
            return x.astype(np.float32)
        else:
            raise ValueError("x phải có ndim = 2 hoặc 3 (dạng (N,T) hoặc (N,T,C)).")

    x_train_3d = to_3d(x_train)
    x_val_3d   = to_3d(x_val)
    x_test_3d  = to_3d(x_test)

    # Cập nhật lại nb_classes sau encode
    nb_classes = int(y_train_oh.shape[1])

    # Log phân bố nhãn sau mapping
    _print_freq("y_train_int (mapped)", y_true_train)
    _print_freq("y_val_int   (mapped)", y_true_val)
    _print_freq("y_test_int  (mapped)", y_true_test)

    return (
        x_train_3d, y_train_oh,
        x_val_3d,   y_val_oh,
        x_test_3d,  y_test_oh,
        y_true_test, nb_classes, y_true_train, y_true_val, enc_ohe
    )

# ====== Tạo model (PyTorch) ======
def create_classifier(classifier_name, input_shape, nb_classes, output_directory,
                      verbose=False, build=True, **kwargs):
    """
    PyTorch version:
      - 'inception' trả về nn.Module (InceptionTime)
      - 'nne' giữ nguyên lớp NNE nhưng bên trong cần gọi PyTorch thay vì Keras
    """
    if classifier_name == 'nne':
        from classifiers import nne  # ensemble cũ
        return nne.Classifier_NNE(output_directory, input_shape, nb_classes, verbose)

    if classifier_name == 'inception':
        from classifiers import inception
        # input_shape là (T, C); PyTorch conv1d cần (B, C, T)
        in_channels = input_shape[-1] if len(input_shape) == 2 else 1
        model = inception.InceptionTime(
            in_channels=in_channels,
            n_classes=nb_classes,
            depth=kwargs.get('depth', 6),
            nb_filters=kwargs.get('nb_filters', 32),
            kernel_size=kwargs.get('kernel_size', 40),  # gần tương ứng Keras 41-1
            use_bottleneck=kwargs.get('use_bottleneck', True),
            bottleneck_channels=kwargs.get('bottleneck_size', 32),
            use_residual=kwargs.get('use_residual', True),
        )
        return model, kwargs.get('batch_size', 64)
    raise ValueError(f"Unknown classifier_name: {classifier_name}")

# ====== Train & Evaluate (PyTorch) ======
def fit_classifier_torch(
    model,
    x_train, y_train_oh,          # train (one-hot)
    x_val,   y_val_oh,  y_true_val,   # VAL (one-hot + int để in metric)
    x_test,  y_test_oh, y_true_test,  # TEST (one-hot + int cho metric cuối & y_pred.npy)
    output_directory,
    batch_size=64, nb_epochs=200, lr=1e-3
):
    """
    Chuẩn học thuật:
    - Train trên TRAIN
    - Chọn best theo VAL (macro-F1 + QWK)
    - Kết thúc: nạp best_model, inference duy nhất trên TEST, lưu y_pred.npy (proba).
    """
    os.makedirs(output_directory, exist_ok=True)

    # ---------- one-hot -> int ----------
    y_train_int = np.argmax(y_train_oh, axis=1).astype(np.int64)
    y_val_int   = np.argmax(y_val_oh,   axis=1).astype(np.int64)
    y_test_int  = np.argmax(y_test_oh,  axis=1).astype(np.int64)

    # ---------- sanity checks ----------
    for name, X, Y in [
        ("train", x_train, y_train_oh),
        ("val",   x_val,   y_val_oh),
        ("test",  x_test,  y_test_oh),
    ]:
        assert X.ndim == 3, f"x_{name} phải (N,T,C); hiện: {X.shape}"
        assert Y.ndim == 2, f"y_{name} one-hot phải (N,C); hiện: {Y.shape}"
        assert X.shape[0] == Y.shape[0], f"N_{name} lệch: X={X.shape[0]}, y={Y.shape[0]}"

    # Số lớp toàn cục (KHÔNG ghi đè bằng max(train))
    C = int(y_train_oh.shape[1])

    # ---------- to torch (B, C, T) ----------
    Xtr = torch.from_numpy(np.transpose(x_train, (0, 2, 1))).to(DEVICE).float()
    Xva = torch.from_numpy(np.transpose(x_val,   (0, 2, 1))).to(DEVICE).float()
    Xte = torch.from_numpy(np.transpose(x_test,  (0, 2, 1))).to(DEVICE).float()

    ytr = torch.from_numpy(y_train_int).to(DEVICE).long()
    yva = torch.from_numpy(y_val_int).to(DEVICE).long()
    yte = torch.from_numpy(y_test_int).to(DEVICE).long()

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(TensorDataset(Xva, yva), batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(TensorDataset(Xte, yte), batch_size=batch_size, shuffle=False, num_workers=0)

    model = model.to(DEVICE).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # ---------- CLASS WEIGHTS đủ C lớp ----------
    counts = np.bincount(y_train_int, minlength=C)  # n_c
    weights = np.zeros(C, dtype=np.float32)
    mask = counts > 0
    weights[mask] = len(y_train_int) / (C * counts[mask])

    print("\n" + "-"*60)
    print("[WEIGHTS] Trọng số các lớp (train):")
    for i, w in enumerate(weights):
        print(f"   Lớp {i:>2} -> weight={w:.6f}")
    print("-"*60 + "\n")

    # ---------- MEDIANS (cần đúng thứ tự index lớp) ----------
    class_medians = (24, 35, 44, 55)  # chỉnh nếu số lớp/ý nghĩa lớp khác
    assert len(class_medians) == C, f"Số median ({len(class_medians)}) != C ({C})"
    print("[MEDIANS] Mapping class index -> median:")
    for i, m in enumerate(class_medians):
        print(f"   Lớp {i:>2} -> median={m}")
    print()
    criterion = HybridLoss(
        class_medians=class_medians,
        class_weights=weights,
        gamma=2.0, beta=0.1
    ).to(DEVICE)
    # ---------- CLASS WEIGHTS (dạng tensor) ----------
    # C = int(y_train_int.max()) + 1
    # counts  = np.bincount(y_train_int, minlength=C)
    # weights = np.where(counts > 0, len(y_train_int) / (C * counts), 0.0).astype(np.float32)
    # weights_tensor = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    # print("Class weights:", weights)

    # criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.05).to(DEVICE)


    # ---------- Train: chọn best theo VAL ----------
    best_state = None
    best_score = -1.0
    best_f1 = 0.0
    best_kappa = -1.0
    start_time = time.time()
    total_loss = []

    for epoch in range(nb_epochs):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            running += loss.item()
            loss.backward()
            optimizer.step()
        total_loss.append(running / max(1, len(train_loader)))

        # --- Eval trên VAL để chọn best ---
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                pred = logits.argmax(dim=1)
                val_preds.append(pred.cpu().numpy())
                val_labels.append(yb.cpu().numpy())

        val_preds  = np.concatenate(val_preds)  if val_preds  else np.array([], dtype=np.int64)
        val_labels = np.concatenate(val_labels) if val_labels else np.array([], dtype=np.int64)

        # Metrics
        val_f1    = f1_score(val_labels, val_preds, average='macro', zero_division=0) if len(val_labels) else 0.0
        val_kappa = cohen_kappa_score(val_labels, val_preds, labels=np.arange(C), weights='quadratic') if len(val_labels) else 0.0
        val_acc   = accuracy_score(val_labels, val_preds) if len(val_labels) else 0.0

        # Tiêu chí chính: 0.5*F1 + 0.5*QWK
        val_score = 0.5 * val_f1 + 0.5 * val_kappa

        # Log gọn theo chu kỳ
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"[Epoch {epoch+1: >4}/{nb_epochs}]  "
                  f"Val Acc: {val_acc:.4f} | Val F1m: {val_f1:.4f} | Val QWK: {val_kappa:.4f} | Score: {val_score:.4f}")

        # Lưu best theo score
        if val_score > best_score:
            best_score = val_score
            best_f1 = val_f1
            best_kappa = val_kappa
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(output_directory, "best_model.pt"))
            print(f"    -> New best on VAL! Score={best_score:.4f} (F1m={best_f1:.4f}, QWK={best_kappa:.4f})  [saved best_model.pt]")

    # ---------- Inference duy nhất trên TEST bằng BEST MODEL ----------
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    all_probas_test, all_preds_test = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb)
            probas = torch.softmax(logits, dim=1)
            preds  = probas.argmax(dim=1)
            all_probas_test.append(probas.cpu().numpy())
            all_preds_test.append(preds.cpu().numpy())

    y_pred_proba = np.concatenate(all_probas_test) if all_probas_test else np.empty((0, C), dtype=np.float32)
    y_pred       = np.concatenate(all_preds_test)  if all_preds_test  else np.empty((0,),   dtype=np.int64)

    # Lưu file NNE cần: dự đoán PROBA của **TEST**
    np.save(os.path.join(output_directory, "loss_training.npy"), np.array(total_loss, dtype=np.float32))
    plot_loss_curve(np.array(total_loss, dtype=np.float32),output_directory)
    np.save(os.path.join(output_directory, "y_pred.npy"), y_pred_proba)   # (N_test, C)

    # ---------- Metrics cuối (TEST) ----------
    acc_final   = accuracy_score(y_true_test, y_pred) if len(y_true_test) and len(y_pred) else 0.0
    kappa_final = cohen_kappa_score(y_true_test, y_pred, labels=np.arange(C), weights='quadratic') if len(y_true_test) and len(y_pred) else 0.0
    print("-"*60)
    duration = time.time() - start_time
    print(f"[DONE.] Best VAL F1: {best_f1:.4f} | Final Acc (TEST): {acc_final:.4f} | Final QWK (TEST): {kappa_final:.4f} | Time: {duration:.1f}s")
    print("-"*60)

    # ---------- Dọn RAM/GPU ----------
    del Xtr, Xva, Xte, ytr, yva, yte, train_loader, val_loader, test_loader
    torch.cuda.empty_cache()
    gc.collect()

    return acc_final, duration

def get_xp_val(xp):
    if xp == 'batch_size':
        xp_arr = [16, 32, 128, 256, 512]
    elif xp == 'use_bottleneck':
        xp_arr = [False]
    elif xp == 'use_residual':
        xp_arr = [False]
    elif xp == 'nb_filters':
        xp_arr = [64]
    elif xp == 'depth':
        xp_arr = [3, 9]
    elif xp == 'kernel_size':
        xp_arr = [8, 64]
    else:
        raise Exception('wrong argument')
    return xp_arr

# ====== Main (chạy InceptionTime như nhánh gốc) ======
if __name__ == "__main__":
    root_dir = r'C:\Users\QUIN\Desktop/InceptionTime_goc'
    xps = ['batch_size']
    # xps = ['use_bottleneck', 'use_residual', 'nb_filters', 'depth', 'kernel_size','batch_size']

    if len(sys.argv) < 2:
        print("Usage: python run_inception_pytorch.py InceptionTime|InceptionTime_xp|run_length_xps|generate_results_csv")
        sys.exit(1)

    if sys.argv[1] == 'InceptionTime':
        classifier_name = 'inception'
        archive_name = 'AAGING'
        nb_iter_ = 1

        datasets_dict = read_all_datasets(root_dir, archive_name)

        for iter_idx in range(nb_iter_):
            print('\t\titer', iter_idx)
            trr = '' if iter_idx == 0 else f'_itr_{iter_idx}'
            tmp_output_directory = os.path.join(root_dir, 'results', classifier_name, archive_name + trr)

            for dataset_name in ['AAGING']:
                print('\t\t\tdataset_name:', dataset_name)

                x_train, y_train, x_val, y_val, x_test, y_test, y_true_test, nb_classes, y_true_train, y_true_val, enc = prepare_data(datasets_dict, dataset_name)
                output_directory = os.path.join(tmp_output_directory, dataset_name)

                temp_output_directory = create_directory(output_directory)
                if temp_output_directory is None:
                    print('Already_done', tmp_output_directory, dataset_name)
                    continue

                input_shape = x_train.shape[1:]  # (T, C)
                model, batch_size = create_classifier(classifier_name, input_shape, nb_classes, output_directory)
                batch_size = 512
                print('Batch size:', batch_size)

                acc, dur = fit_classifier_torch(
                    model,
                    x_train, y_train,
                    x_val,   y_val,  y_true_val,
                    x_test,  y_test, y_true_test,
                    output_directory,
                    batch_size=batch_size, nb_epochs=180, lr=1e-3
                )

                print('\t\t\t\tDONE')
                create_directory(os.path.join(output_directory, 'DONE'))

        # === Ensemble NNE (nếu cần) ===
        classifier_name = 'nne'
        datasets_dict = read_all_datasets(root_dir, archive_name)
        tmp_output_directory = os.path.join(root_dir, 'results', classifier_name, archive_name)

        for dataset_name in ['AAGING']:
            print('\t\t\tdataset_name:', dataset_name)
            x_train, y_train, x_val, y_val, x_test, y_test, y_true_test, nb_classes, y_true_train, y_true_val, enc = prepare_data(datasets_dict, dataset_name)
            output_directory = os.path.join(tmp_output_directory, dataset_name)
            clf = nne.Classifier_NNE(output_directory, x_train.shape[1:], nb_classes, clf_name='inception')
            # lưu ý: bên trong nne.Classifier_NNE.predict cần gọi model PyTorch (load state_dict) thay vì Keras
            clf.fit(x_train, y_train, x_test, y_test, y_true_test)
            print('\t\t\t\tDONE')

    elif sys.argv[1] == 'InceptionTime_xp':
        archive_name = 'AAGING'
        classifier_name = 'inception'
        max_iterations = 1

        datasets_dict = read_all_datasets(root_dir, archive_name)

        for xp in xps:
            xp_arr = get_xp_val(xp)
            print('xp', xp)

            for xp_val in xp_arr:
                print('\txp_val', xp_val)
                kwargs = {xp: xp_val}
                for iter in range(max_iterations):
                    trr = '' if iter == 0 else '_itr_' + str(iter)
                    print('\t\titer', iter)

                    for dataset_name in ['AAGING']:
                        output_directory = root_dir + '/results/' + classifier_name + '/' + '/' + xp + '/' + '/' + str(
                            xp_val) + '/' + archive_name + trr + '/' + dataset_name + '/'
                        print('\t\t\tdataset_name', dataset_name)

                        x_train, y_train, x_val, y_val, x_test, y_test, y_true_test, nb_classes, y_true_train, y_true_val, enc = prepare_data(datasets_dict, dataset_name)
                        size_data = x_train.shape[0] * x_train.shape[1]  # just info

                        temp_output_directory = create_directory(output_directory)
                        if temp_output_directory is None:
                            print('\t\t\t\t', 'Already_done')
                            continue

                        input_shape = x_train.shape[1:]
                        from classifiers import inception
                        model, batch_size = create_classifier(classifier_name, input_shape, nb_classes, output_directory, **kwargs)

                        batch_size = 512
                        print('Batch size:', batch_size)
                        acc, dur = fit_classifier_torch(
                            model,
                            x_train, y_train,
                            x_val,   y_val,  y_true_val,
                            x_test,  y_test, y_true_test,
                            output_directory,
                            batch_size=batch_size, nb_epochs=100, lr=1e-3
                        )

                        create_directory(output_directory + '/DONE')
                        print('\t\t\t\t', 'DONE')

        # Ensemble cho các xp
        archive_name = 'AAGING'
        classifier_name = 'nne'
        datasets_dict = read_all_datasets(root_dir, archive_name)
        tmp_output_directory = root_dir + '/results/' + classifier_name + '/' + archive_name + '/'

        for xp in xps:
            xp_arr = get_xp_val(xp)
            for xp_val in xp_arr:
                clf_name = 'inception/' + xp + '/' + str(xp_val)
                for dataset_name in ['AAGING']:
                    x_train, y_train, x_val, y_val, x_test, y_test, y_true_test, nb_classes, y_true_train, y_true_val, enc = prepare_data(datasets_dict, dataset_name)
                    output_directory = tmp_output_directory + dataset_name + '/'
                    from classifiers import nne
                    clf = nne.Classifier_NNE(output_directory, x_train.shape[1:], nb_classes, clf_name=clf_name)
                    # lưu ý: bên trong nne.Classifier_NNE.predict cần gọi model PyTorch (load state_dict) thay vì Keras
                    clf.fit(x_train, y_train, x_test, y_test, y_true_test)

    elif sys.argv[1] == 'run_length_xps':
        run_length_xps(root_dir)

    elif sys.argv[1] == 'generate_results_csv':
        clfs = []
        itr = '-0-1-2-3-4-'
        inceptionTime = 'nne/inception'
        clfs.append(inceptionTime + itr)
        for xp in xps:
            xp_arr = get_xp_val(xp)
            for xp_val in xp_arr:
                clfs.append(inceptionTime + '/' + xp + '/' + str(xp_val) + itr)
        df = generate_results_csv('results.csv', root_dir, clfs)
        print(df)

    else:
        print("Unknown command.")
