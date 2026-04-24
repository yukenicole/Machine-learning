# =============================================================
# Titanic 存活预测 —— 手写 KNN + KD-tree
# =============================================================
import numpy as np
import pandas as pd
import time
from collections import Counter

# ─────────────────────────────────────────────
# 1. 数据加载与清洗
# ─────────────────────────────────────────────

def load_and_clean(train_path, test_path):
    """
    加载并清洗 Titanic 数据集
    """
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    print("=" * 60)
    print("【原始数据概览】")
    print(f"训练集 shape: {train_df.shape}")
    print(f"测试集 shape: {test_df.shape}")
    print("\n训练集列名:", train_df.columns.tolist())

    # ── 统一列名（兼容 '2urvived' 写法）──────────────────────
    train_df.columns = train_df.columns.str.strip()
    test_df.columns  = test_df.columns.str.strip()

    # 将 '2urvived' 重命名为 'Survived'
    for df in [train_df, test_df]:
        if '2urvived' in df.columns:
            df.rename(columns={'2urvived': 'Survived'}, inplace=True)

    # ── 选取有效特征 ──────────────────────────────────────────
    features = ['Age', 'Fare', 'Sex', 'SibSp', 'Parch', 'Pclass', 'Embarked']
    label    = 'Survived'

    # 统一列名大小写
    for df in [train_df, test_df]:
        df.columns = [c.capitalize() if c.lower() in
                      [f.lower() for f in features + [label]] else c
                      for c in df.columns]
        # 精确重命名
        rename_map = {}
        for col in df.columns:
            for f in features + [label]:
                if col.lower() == f.lower():
                    rename_map[col] = f
        df.rename(columns=rename_map, inplace=True)

    train_df = train_df[features + [label]].copy()
    test_df  = test_df[features + [label]].copy()

    # ── 异常值处理：Fare 中的百万级异常值 ────────────────────
    # 用训练集 Fare 的 99 分位数作为上限截断
    fare_cap = train_df['Fare'].quantile(0.99)
    print(f"\n[异常值处理] Fare 99% 分位数截断上限: {fare_cap:.2f}")
    train_df['Fare'] = train_df['Fare'].clip(upper=fare_cap)
    test_df['Fare']  = test_df['Fare'].clip(upper=fare_cap)

    # ── 缺失值处理 ────────────────────────────────────────────
    # Age：用训练集中位数填充
    age_median = train_df['Age'].median()
    train_df['Age'].fillna(age_median, inplace=True)
    test_df['Age'].fillna(age_median, inplace=True)
    print(f"[缺失值] Age 中位数填充: {age_median}")

    # Embarked：用众数填充
    emb_mode = train_df['Embarked'].mode()[0]
    train_df['Embarked'].fillna(emb_mode, inplace=True)
    test_df['Embarked'].fillna(emb_mode, inplace=True)
    print(f"[缺失值] Embarked 众数填充: {emb_mode}")

    # Fare：用中位数填充（测试集可能有缺失）
    fare_median = train_df['Fare'].median()
    train_df['Fare'].fillna(fare_median, inplace=True)
    test_df['Fare'].fillna(fare_median, inplace=True)

    # ── 特征归一化（Min-Max）────────────────────────────────
    # ⚠️ 归一化对 KNN 极其重要：
    #    KNN 基于距离度量，若各特征量纲差异巨大（如 Age∈[0,80]
    #    vs Fare∈[0,512]），大量纲特征会主导距离计算，导致小量纲
    #    特征几乎失效。归一化将所有特征压缩到 [0,1]，使每个特征
    #    对距离的贡献平等，从而提升分类效果。
    print("\n[归一化] 使用 Min-Max 归一化（基于训练集统计量）")
    feat_min = train_df[features].min()
    feat_max = train_df[features].max()
    feat_range = feat_max - feat_min
    feat_range[feat_range == 0] = 1  # 防止除零

    X_train = (train_df[features].values - feat_min.values) / feat_range.values
    X_test  = (test_df[features].values  - feat_min.values) / feat_range.values
    y_train = train_df[label].values.astype(int)
    y_test  = test_df[label].values.astype(int)

    print(f"\n清洗后 训练集: {X_train.shape}, 测试集: {X_test.shape}")
    return X_train, y_train, X_test, y_test, feat_min, feat_max, features


# ─────────────────────────────────────────────
# 2. 手写 KNN（向量化 + for 循环两种实现）
# ─────────────────────────────────────────────

def knn_predict_vectorized(X_train, y_train, X_test, k):
    """
    向量化 KNN：利用矩阵运算一次性计算所有测试点到训练点的距离
    ||a - b||² = ||a||² + ||b||² - 2·a·bᵀ
    """
    # X_test:  (n_test,  d)
    # X_train: (n_train, d)
    # 计算平方距离矩阵 (n_test, n_train)
    sum_sq_test  = np.sum(X_test  ** 2, axis=1, keepdims=True)   # (n_test, 1)
    sum_sq_train = np.sum(X_train ** 2, axis=1, keepdims=True).T  # (1, n_train)
    dist_sq = sum_sq_test + sum_sq_train - 2 * X_test.dot(X_train.T)
    dist_sq = np.maximum(dist_sq, 0)  # 数值误差修正

    # 取最近 k 个邻居的索引
    knn_indices = np.argpartition(dist_sq, k, axis=1)[:, :k]

    # 投票
    predictions = []
    for i in range(len(X_test)):
        neighbor_labels = y_train[knn_indices[i]]
        vote = Counter(neighbor_labels).most_common(1)[0][0]
        predictions.append(vote)
    return np.array(predictions)


def knn_predict_loop(X_train, y_train, X_test, k):
    """
    for 循环 KNN：逐个测试点计算距离（用于速度对比）
    """
    predictions = []
    for x in X_test:
        dists = np.sqrt(np.sum((X_train - x) ** 2, axis=1))
        nn_idx = np.argsort(dists)[:k]
        vote = Counter(y_train[nn_idx]).most_common(1)[0][0]
        predictions.append(vote)
    return np.array(predictions)


def run_knn_experiment(X_train, y_train, X_test, y_test):
    """
    遍历 k=3~10，记录准确率，并对比向量化与 for 循环速度
    """
    print("\n" + "=" * 60)
    print("【手写 KNN 实验】k = 3 ~ 10")
    print("=" * 60)

    results = {}

    # ── 速度对比（以 k=5 为例）────────────────────────────────
    print("\n--- 速度对比 (k=5) ---")
    t0 = time.time()
    knn_predict_vectorized(X_train, y_train, X_test, k=5)
    t_vec = time.time() - t0
    print(f"  向量化耗时: {t_vec:.4f} s")

    t0 = time.time()
    knn_predict_loop(X_train, y_train, X_test, k=5)
    t_loop = time.time() - t0
    print(f"  for循环耗时: {t_loop:.4f} s")
    print(f"  加速比: {t_loop / t_vec:.1f}x")

    # ── 遍历 k 值 ─────────────────────────────────────────────
    print("\n{:<6} {:<12} {}".format("k", "准确率", "正确数/总数"))
    print("-" * 35)

    best_k, best_acc = 3, 0.0
    for k in range(3, 11):
        preds = knn_predict_vectorized(X_train, y_train, X_test, k)
        acc   = np.mean(preds == y_test)
        correct = np.sum(preds == y_test)
        results[k] = acc
        marker = " ◀ 最优" if acc > best_acc else ""
        if acc > best_acc:
            best_acc, best_k = acc, k
        print(f"k={k:<4} {acc:.4f}       {correct}/{len(y_test)}{marker}")

    print(f"\n✅ 最优 k 值: k={best_k}，测试准确率: {best_acc:.4f}")
    return best_k, best_acc


# ─────────────────────────────────────────────
# 3. 手写 KD-tree（仅用 Age + Fare 两个特征）
# ─────────────────────────────────────────────

class KDNode:
    """KD-tree 节点"""
    __slots__ = ['point', 'label', 'left', 'right', 'split_dim']

    def __init__(self, point, label, split_dim, left=None, right=None):
        self.point     = point      # np.array, shape (2,)
        self.label     = label      # int, 0 or 1
        self.split_dim = split_dim  # 切分维度
        self.left      = left
        self.right     = right


def build_kdtree(points, labels, depth=0):
    """
    递归构建 KD-tree
    points: np.array (n, 2)
    labels: np.array (n,)
    depth:  当前深度（决定切分维度）
    """
    n = len(points)
    if n == 0:
        return None

    # 切分维度：按深度轮换（0=Age, 1=Fare）
    dim = depth % 2

    # 按切分维度排序，取中位数
    sorted_idx = np.argsort(points[:, dim])
    median_idx = n // 2

    # 重排
    points = points[sorted_idx]
    labels = labels[sorted_idx]

    node = KDNode(
        point     = points[median_idx],
        label     = labels[median_idx],
        split_dim = dim,
        left  = build_kdtree(points[:median_idx],    labels[:median_idx],    depth + 1),
        right = build_kdtree(points[median_idx + 1:], labels[median_idx + 1:], depth + 1),
    )
    return node


def kdtree_knn_search(root, query, k):
    """
    在 KD-tree 中搜索距 query 最近的 k 个点
    使用最大堆（用负距离模拟）维护候选集
    返回: [(dist, label), ...]
    """
    # 堆：存 (-dist, label)，堆顶为当前最远邻居
    heap = []   # list of (-dist, label)

    def _push(dist, label):
        """维护大小为 k 的最大堆"""
        if len(heap) < k:
            heap.append((-dist, label))
            # 手动上浮（最大堆）
            _sift_up(len(heap) - 1)
        elif dist < -heap[0][0]:
            heap[0] = (-dist, label)
            _sift_down(0)

    def _sift_up(i):
        while i > 0:
            parent = (i - 1) // 2
            if heap[i][0] > heap[parent][0]:
                heap[i], heap[parent] = heap[parent], heap[i]
                i = parent
            else:
                break

    def _sift_down(i):
        n = len(heap)
        while True:
            largest = i
            l, r = 2 * i + 1, 2 * i + 2
            if l < n and heap[l][0] > heap[largest][0]:
                largest = l
            if r < n and heap[r][0] > heap[largest][0]:
                largest = r
            if largest != i:
                heap[i], heap[largest] = heap[largest], heap[i]
                i = largest
            else:
                break

    def _search(node):
        if node is None:
            return

        # 计算当前节点到 query 的距离
        dist = np.sqrt(np.sum((node.point - query) ** 2))
        _push(dist, node.label)

        dim = node.split_dim
        diff = query[dim] - node.point[dim]

        # 优先搜索 query 所在的子树
        near, far = (node.left, node.right) if diff <= 0 else (node.right, node.left)
        _search(near)

        # 判断是否需要搜索另一侧子树
        # 条件：当前最远邻居距离 > 切分超平面距离，或堆未满
        if len(heap) < k or abs(diff) < -heap[0][0]:
            _search(far)

    _search(root)

    # 按距离升序返回
    result = sorted([(-neg_d, lbl) for neg_d, lbl in heap])
    return result  # [(dist, label), ...]


def run_kdtree_experiment(X_train_raw, y_train, X_test_raw, y_test,
                          feat_min, feat_max, features):
    """
    KD-tree 实验：仅使用 Age 和 Fare 两个特征
    """
    print("\n" + "=" * 60)
    print("【手写 KD-tree 实验】特征: Age + Fare，k=5")
    print("=" * 60)

    # 取出 Age、Fare 的原始（已清洗、未归一化）索引
    age_idx  = features.index('Age')
    fare_idx = features.index('Fare')

    # 重新对 Age+Fare 做归一化（基于训练集）
    train_2d = X_train_raw[:, [age_idx, fare_idx]]
    test_2d  = X_test_raw[:,  [age_idx, fare_idx]]

    # 注意：X_train_raw 已经是归一化后的，直接取对应列即可
    # （若传入的是归一化后的 X_train，则直接使用）

    print(f"\n训练集样本数: {len(train_2d)}，测试集样本数: {len(test_2d)}")
    print("开始构建 KD-tree...")

    t0 = time.time()
    kd_root = build_kdtree(train_2d.copy(), y_train.copy(), depth=0)
    t_build = time.time() - t0
    print(f"KD-tree 构建完成，耗时: {t_build:.4f} s")

    # ── 对测试集逐条查询 ──────────────────────────────────────
    print("\n开始对测试集进行 KD-tree 查询（k=5）...")
    k = 5
    predictions = []
    correct_count = 0

    # 打印前 10 条详细结果
    print("\n【前10条测试样本的 KD-tree 查询结果】")
    print("-" * 70)
    print(f"{'样本':<6} {'5个最近邻标签':<30} {'投票结果':<8} {'真实标签':<8} {'是否正确'}")
    print("-" * 70)

    t0 = time.time()
    for i, (query, true_label) in enumerate(zip(test_2d, y_test)):
        neighbors = kdtree_knn_search(kd_root, query, k=k)
        neighbor_labels = [lbl for _, lbl in neighbors]
        vote = Counter(neighbor_labels).most_common(1)[0][0]
        predictions.append(vote)

        is_correct = (vote == true_label)
        if is_correct:
            correct_count += 1

        # 打印前 10 条
        if i < 10:
            label_str = str(neighbor_labels)
            survived_str = ['死亡(0)' if l == 0 else '存活(1)' for l in neighbor_labels]
            print(f"#{i+1:<5} {str(survived_str):<45} "
                  f"{'存活' if vote==1 else '死亡':<8} "
                  f"{'存活' if true_label==1 else '死亡':<8} "
                  f"{'✓' if is_correct else '✗'}")

    t_query = time.time() - t0
    print("-" * 70)

    predictions = np.array(predictions)
    accuracy = correct_count / len(y_test)

    print(f"\n查询总耗时: {t_query:.4f} s")
    print(f"正确预测数: {correct_count} / {len(y_test)}")
    print(f"✅ KD-tree 测试准确率 (Age+Fare, k=5): {accuracy:.4f}")

    return accuracy


# ─────────────────────────────────────────────
# 4. 主程序入口
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # ── 路径配置（按实际修改）────────────────────────────────
    TRAIN_PATH = "titanic_train_knn.csv"
    TEST_PATH  = "titanic_test_knn.csv"

    # ── Step 1: 数据加载与清洗 ────────────────────────────────
    X_train, y_train, X_test, y_test, feat_min, feat_max, features = \
        load_and_clean(TRAIN_PATH, TEST_PATH)

    # ── Step 2: 手写 KNN 实验 ─────────────────────────────────
    best_k, best_acc = run_knn_experiment(X_train, y_train, X_test, y_test)

    # ── Step 3: 手写 KD-tree 实验 ────────────────────────────
    kd_acc = run_kdtree_experiment(
        X_train, y_train, X_test, y_test,
        feat_min, feat_max, features
    )

    # ── 汇总 ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("【实验汇总】")
    print("=" * 60)
    print(f"  KNN 最优 k 值       : k = {best_k}")
    print(f"  KNN 最高测试准确率  : {best_acc:.4f}")
    print(f"  KD-tree 测试准确率  : {kd_acc:.4f}  (仅 Age+Fare 两特征)")
    print("=" * 60)
