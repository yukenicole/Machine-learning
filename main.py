import argparse
import sys
import os

# 为了能正确导入 src 目录下的模块，需要将其路径添加到 sys.path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(project_root, 'src'))

# -------------------------------------------------------------------
# 导入您的脚本
# from train import ...
# from test import ...
# from knn import ...
# -------------------------------------------------------------------

def placeholder_function(process, algo, data):
    """一个占位符函数，用于演示逻辑。"""
    print("-" * 50)
    print(f"指令接收成功!")
    print(f"  -> 过程 (Process): {process}")
    print(f"  -> 算法 (Algorithm): {algo}")
    print(f"  -> 数据 (Data): {data}")
    print("-" * 50)
    print("\n请注意：这只是一个框架示例。")
    print("您需要将此处的 placeholder_function 调用")
    print("替换为您在 src/ 目录中实现的实际训练和测试函数。")


def main():
    """
    主函数，用于解析命令行参数并调用相应的功能。
    """
    parser = argparse.ArgumentParser(
        description="机器学习项目主控制器",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument(
        '--algo',
        type=str,
        required=True,
        choices=['svm', 'knn', 'logistic'],
        help="选择要使用的算法。\n可选: 'svm', 'knn', 'logistic'"
    )

    parser.add_argument(
        '--data',
        type=str,
        required=True,
        choices=['titanic', 'mnist', 'house'],
        help="选择要使用的数据集。\n可选: 'titanic', 'mnist', 'house'"
    )

    parser.add_argument(
        '--process',
        type=str,
        required=True,
        choices=['train', 'test'],
        help="选择要执行的过程。\n可选: 'train' (训练模型), 'test' (测试模型)"
    )

    args = parser.parse_args()

    # --- 在这里添加您的逻辑 ---
    # 以下是一个简单的逻辑判断示例，您可以根据您的项目进行修改
    
    print(f"正在执行: {args.process} - 使用算法: {args.algo} - 在数据集: {args.data} 上")

    # 调用占位符函数来演示
    placeholder_function(args.process, args.algo, args.data)
    
    # 实际使用时，您会根据参数调用具体的函数，例如：
    # if args.process == 'train':
    #     if args.algo == 'svm' and args.data == 'titanic':
    #         train_svm_on_titanic() 
    #     elif args.algo == 'logistic' and args.data == 'mnist':
    #         train_logistic_on_mnist()
    #     # ... etc.
    # elif args.process == 'test':
    #     if args.algo == 'svm' and args.data == 'titanic':
    #         test_svm_on_titanic()
    #     # ... etc.

if __name__ == '__main__':
    main()
