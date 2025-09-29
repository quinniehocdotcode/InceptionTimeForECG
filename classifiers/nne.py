# classifiers/nne.py  (PyTorch version)
import os
import time
import gc
import re
import numpy as np
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, 
                             cohen_kappa_score, classification_report)
from utils.utils import calculate_metrics, create_directory, check_if_file_exits, print_confusion_matrix, plot_loss_curve
from utils.constants import UNIVARIATE_ARCHIVE_NAMES as ARCHIVE_NAMES


# ---- Adapter: nạp model PyTorch và dự đoán proba ----
class PyTorchInceptionAdapter:
    """
    Giữ API .predict(...) giống bản Keras để NNE không phải đổi.
    Tự suy luận in_channels và n_classes từ x_test / y_test / y_true.
    Nạp weight từ {curr_dir}/best_model.pt (fallback last_model.pt).
    """
    def __init__(self, model_dir):
        self.model_dir = model_dir

    def _infer_shapes(self, x_test, y_test, y_true):
        # x_test shape: (N, T) hoặc (N, T, C)
        if x_test.ndim == 2:
            N, T = x_test.shape
            C = 1
        elif x_test.ndim == 3:
            N, T, C = x_test.shape
        else:
            raise ValueError("x_test phải có ndim = 2 hoặc 3")
        # n_classes
        if y_test is not None and y_test.ndim == 2:
            n_classes = y_test.shape[1]
        else:
            n_classes = int(np.unique(y_true).size)
        return N, T, C, n_classes

    def _load_model(self, in_channels, n_classes):
        from classifiers import inception  # phải có InceptionTime(nn.Module)
        model = inception.InceptionTime(
            in_channels=in_channels,
            n_classes=n_classes,
            # các tham số dưới đây nên khớp lúc train
            depth=6, nb_filters=32, kernel_size=40,
            use_bottleneck=True, bottleneck_channels=32, use_residual=True,
        ).double()

        # ưu tiên best_model.pt, fallback last_model.pt
        best_path = os.path.join(self.model_dir, "best_model.pt")
        last_path = os.path.join(self.model_dir, "last_model.pt")
        ckpt_path = best_path if os.path.exists(best_path) else last_path
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Không tìm thấy weight tại: {best_path} hoặc {last_path}")

        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        return model

    def predict(self, x_test, y_true, x_train, y_train, y_test, return_df_metrics=True):
        """
        Trả về:
          - Nếu return_df_metrics=True: dataframe metrics (giống calculate_metrics).
          - Nếu False: trả về y_pred_proba (N, K) để NNE cộng/trung bình.
        """
        N, T, C, n_classes = self._infer_shapes(x_test, y_test, y_true)

        # to tensor (B,C,T), dùng float64 theo gu của chị
        X = x_test.astype(np.float64)
        if X.ndim == 2:
            X = X[:, :, None]  # (N,T)->(N,T,1)
        X_t = torch.from_numpy(np.transpose(X, (0, 2, 1)))  # (N,C,T)

        # load model + predict
        model = self._load_model(in_channels=C, n_classes=n_classes)
        with torch.no_grad():
            logits = model(X_t)
            proba = F.softmax(logits, dim=1).cpu().numpy()

        if return_df_metrics:
            y_pred = proba.argmax(axis=1)
            df = calculate_metrics(y_true, y_pred, 0.0)
            
            # dọn GPU (nếu có)
            del model, X_t, logits
            torch.cuda.empty_cache()
            gc.collect()
            return df
        else:
            # dọn GPU (nếu có)
            del model, X_t, logits
            torch.cuda.empty_cache()
            gc.collect()
            return proba
        


class Classifier_NNE:

    def create_classifier(self, model_name, input_shape, nb_classes, output_directory,
                          verbose=False, build=True):
        # match 'inception', 'inception/xxx', ...
        if self.check_if_match(r'inception.*', model_name):
            # thay vì trả về Classifier_INCEPTION (Keras),
            # ta trả về adapter PyTorch cho đúng đường dẫn model_dir
            return PyTorchInceptionAdapter(output_directory)

    def check_if_match(self, rex, name2):
        pattern = re.compile(rex)
        return pattern.match(name2)

    def __init__(self, output_directory, input_shape, nb_classes, verbose=False, nb_iterations=5,
                 clf_name='inception'):
        self.classifiers = [clf_name]
        out_add = ''
        for cc in self.classifiers:
            out_add += cc + '-'
        self.archive_name = ARCHIVE_NAMES[0]
        self.iterations_to_take = [i for i in range(nb_iterations)]
        for cc in self.iterations_to_take:
            out_add += str(cc) + '-'

        # ví dụ: results/nne/ -> results/nne/inception-0-1-2-3-4-/
        self.output_directory = output_directory.replace('nne', 'nne' + '/' + out_add)
        create_directory(self.output_directory)

        self.dataset_name = output_directory.split('/')[-2]
        self.verbose = verbose
        # models_dir: nơi chứa kết quả từng iteration để lấy y_pred.npy hoặc weights
        self.models_dir = output_directory.replace('nne', 'classifier')

    def fit(self, x_train, y_train, x_test, y_test, y_true):
        """
        Ensemble các mô hình đã train (khởi tạo khác nhau).
        Nếu đã có {curr_dir}/y_pred.npy thì load, không thì dùng adapter để predict rồi lưu lại.
        """
        start_time = time.time()
        # y_test có thể là one-hot → y_pred (proba) cần cùng shape
        if y_test.ndim == 2:
            y_pred = np.zeros_like(y_test, dtype=np.float64)
        else:
            # nếu không có one-hot, ước chừng số lớp từ y_true
            n_classes = int(np.unique(y_true).size)
            y_pred = np.zeros((y_true.shape[0], n_classes), dtype=np.float64)

        ll = 0

        for model_name in self.classifiers:
            for itr in self.iterations_to_take:
                itr_str = '' if itr == 0 else f'_itr_{itr}'
                curr_archive_name = self.archive_name + itr_str

                # ví dụ: results/classifier/inception/AAGING/_itr_k/...
                curr_dir = self.models_dir.replace('classifier', model_name).replace(
                    self.archive_name, curr_archive_name
                )

                # adapter sẽ dùng curr_dir để tìm best_model.pt/last_model.pt
                model_adapter = self.create_classifier(model_name, None, None, curr_dir, build=False)

                predictions_file_name = os.path.join(curr_dir, 'y_pred.npy')

                if check_if_file_exits(predictions_file_name):
                    curr_y_pred = np.load(predictions_file_name)
                else:
                    # tính dự đoán proba bằng PyTorch
                    curr_y_pred = model_adapter.predict(
                        x_test, y_true, x_train, y_train, y_test, return_df_metrics=False
                    )

                    # lưu lại để lần sau không phải tính
                    np.save(predictions_file_name, curr_y_pred)

                y_pred += curr_y_pred
                ll += 1

        # trung bình dự đoán
        y_pred = y_pred / max(ll, 1)

        # lưu proba cuối cùng
        np.save(os.path.join(self.output_directory, 'y_pred.npy'), y_pred)

        # ra nhãn
        y_pred_lbl = np.argmax(y_pred, axis=1)
        print_confusion_matrix(self.output_directory ,y_true, y_pred, [0,1,2,3])
        duration = time.time() - start_time
        df_metrics = calculate_metrics(y_true, y_pred_lbl, duration)
        df_metrics.to_csv(os.path.join(self.output_directory, 'df_metrics.csv'), index=False)
        gc.collect()
