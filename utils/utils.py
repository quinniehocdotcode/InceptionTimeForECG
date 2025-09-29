from builtins import print
import numpy as np
import pandas as pd
import matplotlib
import random
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.model_selection import train_test_split
matplotlib.use('agg')

import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = 'Arial'

import os
import operator
import utils

from utils.constants import UNIVARIATE_DATASET_NAMES as DATASET_NAMES
from utils.constants import UNIVARIATE_ARCHIVE_NAMES  as ARCHIVE_NAMES
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, 
                             cohen_kappa_score)
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.preprocessing import LabelEncoder


def check_if_file_exits(file_name):
    return os.path.exists(file_name)


def readucr(filename, delimiter=','):
    data = np.loadtxt(filename, delimiter=delimiter)
    Y = data[:, 0]
    X = data[:, 1:]
    return X, Y


def readsits(filename, delimiter=','):
    data = np.loadtxt(filename, delimiter=delimiter)
    Y = data[:, -1]
    X = data[:, :-1]
    return X, Y


def create_directory(directory_path):
    if os.path.exists(directory_path):
        return None
    else:
        try:
            os.makedirs(directory_path)
        except:
            # in case another machine created the path meanwhile !:(
            return None
        return directory_path


def read_dataset(root_dir, archive_name, dataset_name):
    datasets_dict = {}

    file_name = root_dir + '/archives/' + archive_name + '/' + dataset_name + '/' + dataset_name
    x_train, y_train = readucr(file_name + '_TRAIN')
    x_test, y_test = readucr(file_name + '_TEST')
    datasets_dict[dataset_name] = (x_train.copy(), y_train.copy(), x_test.copy(),
                                   y_test.copy())

    return datasets_dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def stratified_val_split_by_id(label_group_age, val_size=0.2, random_state=42):

    df = label_group_age
    # (A) Kiểm tra xung đột nhãn trong cùng một ID
    nunq = df.groupby("ID")["Age_group"].nunique()
    conflicted_ids = nunq[nunq > 1].index.tolist()

    # (B) Tạo NHÃN-Ở-MỨC-ID = mode(Age_group) của từng ID
    id_label = (
        df.groupby("ID")["Age_group"]
          .agg(lambda s: s.value_counts().idxmax())
          .reset_index()
    )
    X_ids = id_label["ID"].to_numpy()
    y_ids = id_label["Age_group"].to_numpy()

    # (C) Kiểm tra mỗi lớp có đủ ID để stratify
    vc = pd.Series(y_ids).value_counts()
    too_small = vc[vc < 2]  # lớp có <2 ID sẽ khó split 80/20
    if len(too_small):
        print("[CẢNH BÁO] Có lớp có < 2 ID:", too_small.to_dict(),
              "→ cân nhắc tăng test_size (vd 0.3) hoặc gộp lớp hiếm.")

    # (D) Split THEO ID (stratify=y_ids) → không rò rỉ ID
    train_ids, val_ids = train_test_split(
        X_ids,
        test_size=val_size,
        random_state=random_state,
        stratify=y_ids
    )
    info = {
        "conflicted_ids": conflicted_ids,          # ID có nhiều nhãn ở sample-level
        "class_counts_id_level": vc.to_dict(),     # phân bố lớp ở mức ID
        "n_train_id": len(train_ids),
        "n_val_id": len(val_ids),
    }
    return train_ids, val_ids, info

def read_all_datasets(root_dir, archive_name):
    datasets_dict = {}

    if archive_name == 'AAGING':

        dataset_names = 'AAGING'

        try:

            x_train_df = pd.read_csv(f"{root_dir}/data/rri_hrv_train_syn.csv", header=0)
            y_train = pd.read_csv(f"{root_dir}/data/y_rri_hrv_train_syn.csv", header=0).values
            x_test = pd.read_csv(f"{root_dir}/data/rri_hrv_test_syn.csv", header=0).values
            y_test = pd.read_csv(f"{root_dir}/data/y_test.csv", header=0).values
            
            # 2) Kiểm tra schema bắt buộc
            for col in ["ID", "Age_group"]:
                if col not in x_train_df.columns:
                    raise ValueError(f"Thiếu cột `{col}` trong rri_train.csv")

            label_group_age = x_train_df[["ID", "Age_group"]].copy()
            # Tách ID theo hàm an toàn ở trên
            train_ids, val_ids, info = stratified_val_split_by_id(label_group_age,
                                                                val_size=0.2, random_state=42)

            # Đổ xuống sample-level
            train_df = x_train_df[x_train_df["ID"].isin(set(train_ids))].copy()
            val_df   = x_train_df[x_train_df["ID"].isin(set(val_ids))].copy()
      
            feature_cols = [c for c in train_df.columns if c not in ["ID", "Age_group"]]

            x_train = train_df[feature_cols].to_numpy()
            y_train = train_df["Age_group"].to_numpy()

            x_val = val_df[feature_cols].to_numpy()
            y_val = val_df["Age_group"].to_numpy()

            # Sanity check: không có ID giao nhau
            assert set(train_df.ID).isdisjoint(set(val_df.ID)), "Rò rỉ ID giữa train và val!"
            print("Info:", info)

        except FileNotFoundError as e:
            print(f"Lỗi: Không tìm thấy file dữ liệu. Hãy chắc chắn thư mục 'data' tồn tại và chứa đủ file.")
            print(f"Chi tiết lỗi: {e}")
            exit() # Thoát chương trình nếu không có dữ liệu

  
        datasets_dict[dataset_names] = (x_train.copy(), y_train.copy(),x_val.copy(), y_val.copy(), x_test.copy(),
                                           y_test.copy())
            
    elif archive_name == 'SITS':
        # Giữ nguyên logic cho các kho lưu trữ khác
        return read_sits_xps(root_dir)
    else:
        print('Lỗi: Tên kho lưu trữ không hợp lệ.')
        exit()

    return datasets_dict


def calculate_metrics(y_true, y_pred, duration):
    res = pd.DataFrame(data=np.zeros((1, 7), dtype=float), index=[0],
                       columns=['accuracy','bac','qwk','precision', 'f1-score', 'recall', 'duration'])
    all_classes = np.unique(y_true)

    res['accuracy'] =  accuracy_score(y_true, y_pred)
    res['bac'] = balanced_accuracy_score(y_true, y_pred)
    res['qwk'] = cohen_kappa_score(y_true, y_pred, weights='quadratic', labels=all_classes)
    res['precision'] = precision_score(y_true, y_pred, average='macro')
    res['f1-score'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    res['recall'] = recall_score(y_true, y_pred, average='macro')
    res['duration'] = duration
    return res


def save_test_duration(file_name, test_duration):
    res = pd.DataFrame(data=np.zeros((1, 1), dtype=float), index=[0],
                       columns=['test_duration'])
    res['test_duration'] = test_duration
    res.to_csv(file_name, index=False)
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_loss_curve(loss, out_path="loss_plot.png"):
    """
    Vẽ biểu đồ loss từ file .npy và lưu ra file .png
    
    Args:
        npy_path (str): đường dẫn tới file .npy chứa loss
        out_path (str): đường dẫn file .png muốn lưu
    """
    # 1. Load loss

    # 2. Vẽ biểu đồ
    plt.figure(figsize=(8,5))
    plt.plot(loss, label="Training loss", color="blue")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Biểu đồ Loss theo Epoch")
    plt.legend()
    plt.grid(True)

    # 3. Lưu hình
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✅ Đã lưu biểu đồ loss tại: {out_path}")


# --- Ví dụ dùng ---
# plot_loss_curve("results/inception/AAGING/AAGING/loss_training.npy",
#                 "results/inception/AAGING/AAGING/loss_training.png")

def print_confusion_matrix(out_path, y_true, y_pred, class_names=[0,1,2,3]):
    """
    Vẽ và lưu confusion matrix hiển thị cả số lượng và % nhầm lẫn.

    Args:
        out_path (str): Đường dẫn folder để lưu ảnh (vd: "result/")
        y_true (array-like): Nhãn thật (1D)
        y_pred (array-like or logits): Dự đoán (1D hoặc 2D logits)
        class_names (list): Danh sách tên lớp để hiển thị
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Nếu y_pred là xác suất/logits -> argmax
    if y_pred.ndim == 2 and y_pred.shape[1] > 1:
        y_pred = y_pred.argmax(axis=1)

    cm = confusion_matrix(y_true, y_pred, labels=class_names)

    # Normalized theo từng hàng (true label)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # Chuẩn bị text hiển thị: "count\n(percent)"
    annot = np.empty_like(cm).astype(str)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            c = cm[i, j]
            p = cm_normalized[i, j]
            if np.isnan(p):  # tránh chia cho 0
                annot[i, j] = f"{c}\n(0.00)"
            else:
                annot[i, j] = f"{c}\n({p:.2f})"

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=annot, fmt='', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, cbar=True)

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.title('Confusion Matrix (Counts + %)')

    save_path = out_path.rstrip("/") + "/matrix_confusion.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")

def transform_labels(y_train, y_val, y_test):
    """
    Transform label to min=0 and continuous
    Ví dụ: nếu nhãn gốc [1,3,4] ---> [0,1,2]
    """
    encoder = LabelEncoder()

    # B1: concat toàn bộ y
    all_y = np.concatenate((y_train, y_val, y_test), axis=0)

    # B2: fit encoder trên tất cả nhãn
    encoder.fit(all_y)

    # B3: transform toàn bộ
    all_y_encoded = encoder.transform(all_y)

    # B4: tách ra lại theo kích thước ban đầu
    n_train = len(y_train)
    n_val   = len(y_val)
    n_test  = len(y_test)

    new_y_train = all_y_encoded[:n_train]
    new_y_val   = all_y_encoded[n_train:n_train+n_val]
    new_y_test  = all_y_encoded[n_train+n_val:]

    return new_y_train, new_y_val, new_y_test, encoder


# Trong file: utils/utils.py

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

# Trong file chứa hàm generate_results_csv (có thể là utils/utils.py hoặc main.py)

import pandas as pd
import numpy as np
import os
# Đảm bảo có import read_all_datasets nếu cần
# from .utils import read_all_datasets 

def generate_results_csv(output_file_name, root_dir, clfs):
    """
    Phiên bản nâng cấp:
    - Giữ nguyên tên hàm và tham số.
    - Tự động đọc các cột mới 'bac', 'qwk' nếu có.
    - Định dạng lại DataFrame kết quả để có các cột mong muốn.
    """
    # === THAY ĐỔI #1: Khởi tạo DataFrame với tất cả các cột có thể có ===
    # Bao gồm cả các cột mới để đảm bảo thứ tự đúng
    all_possible_columns = [
        'classifier_name', 'archive_name', 'dataset_name', 'iteration',
        'precision', 'accuracy', 'recall', 'f1-score', 
        'bac', 'qwk', 'duration'
    ]
    res = pd.DataFrame(columns=all_possible_columns)

    for archive_name in ['AAGING']:
        # Giữ nguyên logic đọc datasets_dict để lấy danh sách keys
        datasets_dict = read_all_datasets(root_dir, archive_name)
        
        for classifier_name in clfs:
            for dataset_name in datasets_dict.keys():
                # Đường dẫn đến file df_metrics.csv
                output_dir = os.path.join(root_dir, 'results', classifier_name,
                                          archive_name, dataset_name, 'df_metrics.csv')
                
                if not os.path.exists(output_dir):
                    continue
                
                try:
                    df_metrics = pd.read_csv(output_dir)
                    
                    # Thêm các thông tin định danh
                    df_metrics['classifier_name'] = classifier_name
                    df_metrics['archive_name'] = archive_name
                    df_metrics['dataset_name'] = dataset_name
                    df_metrics['iteration'] = 0 # Giữ nguyên logic cũ
                    
                    # Nối vào DataFrame tổng. `concat` sẽ tự động khớp các cột theo tên.
                    # Các cột không tồn tại trong df_metrics sẽ được điền là NaN (Not a Number).
                    res = pd.concat((res, df_metrics), ignore_index=True)
                except Exception as e:
                    print(f"Lỗi khi đọc hoặc xử lý file {output_dir}: {e}")

    if res.empty:
        print("Không tìm thấy kết quả nào để tổng hợp.")
        # Trả về DataFrame rỗng với các cột đã định nghĩa
        return pd.DataFrame(columns=['classifier_name', 'archive_name', 'dataset_name', 
                                     'Accuracy (%)', 'BAC (%)', 'QWK', 'Precision', 'F1-Score'])

    # === THAY ĐỔI #2: Xử lý và định dạng lại DataFrame cuối cùng ===
    
    # Lọc các classifiers được yêu cầu
    res = res.loc[res['classifier_name'].isin(clfs)].copy()

    # Đổi tên cột và định dạng các giá trị
    # Dùng .get(col, col) để tránh lỗi nếu cột không tồn tại
    res = res.rename(columns={
        'accuracy': 'Accuracy (%)',
        'bac': 'BAC (%)',
        'qwk': 'QWK',
        'precision': 'Precision',
        'f1-score': 'F1-Score'
    })

    # Chuyển đổi sang dạng % và làm tròn
    for col_name in ['Accuracy (%)', 'BAC (%)', 'Precision', 'F1-Score', 'recall']:
        # Kiểm tra xem cột có tồn tại và không phải toàn là NaN không
        if col_name in res.columns and res[col_name].notna().any():
            res[col_name] = res[col_name] * 100
            res[col_name] = res[col_name].round(2)

    # Làm tròn các cột khác nếu cần
    # if 'QWK' in res.columns:
    #     res['QWK'] = res['QWK'].round(4)
    # if 'duration' in res.columns:
    #     res['duration'] = res['duration'].round(2)

    # === THAY ĐỔI #3: Chọn và sắp xếp lại các cột cuối cùng để hiển thị ===
    final_columns_to_show = [
        'classifier_name', 'dataset_name', 'Accuracy (%)', 'BAC (%)', 'QWK', 
        'Precision', 'F1-Score', 'recall', 'duration'
    ]
    
    # Lấy ra các cột tồn tại trong DataFrame `res` để tránh lỗi
    existing_final_columns = [col for col in final_columns_to_show if col in res.columns]
    res_final = res[existing_final_columns]

    # Lưu file CSV tổng hợp
    final_output_path = os.path.join(root_dir, output_file_name)
    res_final.to_csv(final_output_path, index=False)
    print(f"Đã lưu kết quả tổng hợp vào: {final_output_path}")

    return res_final


def plot_epochs_metric(hist, file_name, metric='loss'):
    plt.figure()
    plt.plot(hist.history[metric])
    plt.plot(hist.history['val_' + metric])
    plt.title('model ' + metric)
    plt.ylabel(metric, fontsize='large')
    plt.xlabel('epoch', fontsize='large')
    plt.legend(['train', 'val'], loc='upper left')
    plt.savefig(file_name, bbox_inches='tight')
    plt.close()


def save_logs(output_directory, hist, y_pred, y_true, duration,
              lr=True, plot_test_acc=True):
    hist_df = pd.DataFrame(hist.history)
    hist_df.to_csv(output_directory + 'history.csv', index=False)

    df_metrics = calculate_metrics(y_true, y_pred, duration)
    df_metrics.to_csv(output_directory + 'df_metrics.csv', index=False)

    index_best_model = hist_df['loss'].idxmin()
    row_best_model = hist_df.loc[index_best_model]

    df_best_model = pd.DataFrame(data=np.zeros((1, 6), dtype=float), index=[0],
                                 columns=['best_model_train_loss', 'best_model_val_loss', 'best_model_train_acc',
                                          'best_model_val_acc', 'best_model_learning_rate', 'best_model_nb_epoch'])

    df_best_model['best_model_train_loss'] = row_best_model['loss']
    if plot_test_acc:
        df_best_model['best_model_val_loss'] = row_best_model['val_loss']
    df_best_model['best_model_train_acc'] = row_best_model['acc']
    if plot_test_acc:
        df_best_model['best_model_val_acc'] = row_best_model['val_acc']
    if lr == True:
        df_best_model['best_model_learning_rate'] = row_best_model['lr']
    df_best_model['best_model_nb_epoch'] = index_best_model

    df_best_model.to_csv(output_directory + 'df_best_model.csv', index=False)

    if plot_test_acc:
        # plot losses
        plot_epochs_metric(hist, output_directory + 'epochs_loss.png')

    return df_metrics


def create_synthetic_dataset(pattern_len=[0.25], pattern_pos=[0.1, 0.65], ts_len=128, ts_n=128):
    random.seed(1234)
    np.random.seed(1234)

    nb_classes = len(pattern_pos) * len(pattern_len)

    out_dir = '/b/home/uha/hfawaz-datas/dl-tsc/archives/UCRArchive_2018/BinaryData/'

    create_directory(out_dir)

    x_train = np.random.normal(0.0, 0.1, size=(ts_n, ts_len))
    x_test = np.random.normal(0.0, 0.1, size=(ts_n, ts_len))

    y_train = np.random.randint(low=0, high=nb_classes, size=(ts_n,))
    y_test = np.random.randint(low=0, high=nb_classes, size=(ts_n,))

    # make sure at least each class has one example
    y_train[:nb_classes] = np.arange(start=0, stop=nb_classes, dtype=np.int32)
    y_test[:nb_classes] = np.arange(start=0, stop=nb_classes, dtype=np.int32)

    # each class is defined with a certain combination of pattern_pos and pattern_len
    # with one pattern_len and two pattern_pos we can create only two classes
    # example:  class 0 _____-_  & class 1 _-_____

    # create the class definitions
    class_def = [None for i in range(nb_classes)]

    idx_class = 0
    for pl in pattern_len:
        for pp in pattern_pos:
            class_def[idx_class] = {'pattern_len': int(pl * ts_len),
                                    'pattern_pos': int(pp * ts_len)}
            idx_class += 1

    # create the dataset
    for i in range(ts_n):
        # for the train
        c = y_train[i]
        curr_pattern_pos = class_def[c]['pattern_pos']
        curr_pattern_len = class_def[c]['pattern_len']
        x_train[i][curr_pattern_pos:curr_pattern_pos + curr_pattern_len] = \
            x_train[i][curr_pattern_pos:curr_pattern_pos + curr_pattern_len] + 1.0

        # for the test
        c = y_test[i]
        curr_pattern_pos = class_def[c]['pattern_pos']
        curr_pattern_len = class_def[c]['pattern_len']
        x_test[i][curr_pattern_pos:curr_pattern_pos + curr_pattern_len] = \
            x_test[i][curr_pattern_pos:curr_pattern_pos + curr_pattern_len] + 1.0

    # znorm
    x_train = (x_train - x_train.mean(axis=1, keepdims=True)) \
              / x_train.std(axis=1, keepdims=True)

    x_test = (x_test - x_test.mean(axis=1, keepdims=True)) \
             / x_test.std(axis=1, keepdims=True)

    # visualize example
    # plt.figure()
    # colors = generate_array_of_colors(nb_classes)
    # for c in range(nb_classes):
    #     plt.plot(x_train[y_train == c][0], color=colors[c], label='class-' + str(c))
    # plt.legend(loc='best')
    # plt.savefig('out.pdf')
    # exit()

    # np.save(out_dir+'x_train.npy',x_train)
    # np.save(out_dir+'y_train.npy',y_train)
    # np.save(out_dir+'x_test.npy',x_test)
    # np.save(out_dir+'y_test.npy',y_test)

    # print('Done creating dataset!')

    return x_train, y_train, x_test, y_test


def generate_array_of_colors(n):
    # https://www.quora.com/How-do-I-generate-n-visually-distinct-RGB-colours-in-Python
    ret = []
    r = int(random.random() * 256)
    g = int(random.random() * 256)
    b = int(random.random() * 256)
    alpha = 1.0
    step = 256 / n
    for i in range(n):
        r += step
        g += step
        b += step
        r = int(r) % 256
        g = int(g) % 256
        b = int(b) % 256
        ret.append((r / 255, g / 255, b / 255, alpha))
    return ret


def read_sits_xps(root_dir):
    datasets_dict = {}
    path_to_data = root_dir + 'archives/SITS/resampled-SITS/'
    path_to_test = root_dir + 'archives/SITS/' + 'SatelliteFull_TEST_1000.csv'

    x_test, y_test = readsits(path_to_test)

    for subdir, dirs, files in os.walk(path_to_data):
        for file_name in files:
            arr = file_name.split('.')
            dataset_name = arr[0]
            file_type = arr[1]
            if file_type == 'csv':
                x_train, y_train = readsits(subdir + '/' + file_name)

                datasets_dict[dataset_name] = (x_train.copy(), y_train.copy(), x_test.copy(),
                                               y_test.copy())

    return datasets_dict


def resample_dataset(x, rate):
    new_x = np.zeros(shape=(x.shape[0], rate))
    from scipy import signal
    for i in range(x.shape[0]):
        f = signal.resample(x[0], rate)
        new_x[i] = f
    return new_x


def run_length_xps(root_dir):
    archive_name = ARCHIVE_NAMES[0]
    dataset_name = 'InlineSkate'
    datasets_dict = read_dataset(root_dir, archive_name, dataset_name)

    lengths = [2 ** i for i in range(5, 12)]

    x_train = datasets_dict[dataset_name][0]
    y_train = datasets_dict[dataset_name][1]
    x_test = datasets_dict[dataset_name][2]
    y_test = datasets_dict[dataset_name][3]

    new_archive_name = 'AAGING'

    for l in lengths:
        new_x_train = resample_dataset(x_train, l)
        new_x_test = resample_dataset(x_test, l)
        new_dataset_name = dataset_name + '-' + str(l)
        new_dataset_dir = root_dir + 'archives/' + new_archive_name + '/' + new_dataset_name + '/'
        create_directory(new_dataset_dir)

        np.save(new_dataset_dir + 'x_train.npy', new_x_train)
        np.save(new_dataset_dir + 'y_train.npy', y_train)
        np.save(new_dataset_dir + 'x_test.npy', new_x_test)
        np.save(new_dataset_dir + 'y_test.npy', y_test)
