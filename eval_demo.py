"""RAGAS 评估演示：运行后输出各维度分数（需要 OPENAI_API_KEY）"""

import os
import sys

from src.evaluation.ragas_eval import evaluate_with_baseline

QUESTIONS = [
    "我的订单什么时候发货？",
    "如何修改收货地址？",
    "退货需要什么条件？",
    "会员有什么权益？",
]

ANSWERS = [
    "工作日16:00前下单当日发货，之后次日发货，配送时间1-5个工作日。",
    "在订单状态为'处理中'时可自助修改地址。已发货订单需联系客服。",
    "签收后7天内可无理由退货，商品需完好。质量问题30天内可退换。",
    "注册即享银卡会员。年消费满5000元升级金卡，享9折和优先客服。",
]

CONTEXTS = [
    ["发货时效：工作日16:00前下单当日发货，之后次日发货。配送时间1-5个工作日。"],
    ["修改地址：在订单状态为'处理中'时可自助修改收货地址。已发货订单需联系客服人工处理。"],
    ["退货政策：自签收之日起7天内可申请无理由退货，商品需保持完好。质量问题30天内可退换。"],
    ["会员权益：注册即享银卡会员。年消费满5000元升级金卡，享9折和优先客服通道。"],
]

GROUND_TRUTHS = [
    "工作日16:00前下单当日发货，之后次日发货，配送1-5个工作日。",
    "处理中订单可自助修改地址，已发货需联系客服。",
    "7天内无理由退货商品完好，质量问题30天内可退换。",
    "注册银卡，年消费5000元升级金卡享9折和优先客服。",
]


def run_evaluation():
    print("=" * 60)
    print("RAGAS 评估报告")
    print("=" * 60)

    try:
        result = evaluate_with_baseline(QUESTIONS, ANSWERS, CONTEXTS, GROUND_TRUTHS)
        print(f"\n各维度分数:")
        for metric, score in result["scores"].items():
            print(f"  {metric}: {score:.4f} ({result['grades'][metric]})")
        print(f"\n{result['summary']}")
    except Exception as e:
        if "api_key" in str(e).lower() or "credentials" in str(e).lower():
            print("\n  [跳过] RAGAS 评估需要 OPENAI_API_KEY 环境变量")
            print("  设置后运行: python eval_demo.py")
        else:
            raise


if __name__ == "__main__":
    run_evaluation()
