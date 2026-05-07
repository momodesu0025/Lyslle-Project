# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 19:16:57 2025

@author: yuton
"""

import os
import json
import pandas as pd
from openai import OpenAI

# ⚠️ 设置API Key
os.environ["OPENAI_API_KEY"] = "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"  # TODO: 替换！
client = OpenAI()

# 读取评估标准
print("📖 加载CTRS-R评估标准...")
with open('data/evaluation_instructions.txt', 'r', encoding='utf-8') as f:
    evaluation_instructions = f.read()

def evaluate_single_dialog(dialog_content, dialog_info):
    """
    使用GPT-4o和CTRS-R标准评估单个对话
    
    Args:
        dialog_content: 对话内容
        dialog_info: 对话元数据（dict）
    
    Returns:
        dict: 评估结果（包含11个维度的分数和总分）
    """
    
    # 构建评估提示
    prompt = f"""
{evaluation_instructions}

--- DIALOGUE TO EVALUATE ---

**Context:**
- Therapist Personality: {dialog_info.get('therapist_p', 'N/A')}
- Patient Situation: {dialog_info.get('situation', 'N/A')}

**Dialogue Content:**
{dialog_content}

--- END DIALOGUE ---

Now provide your CTRS-R evaluation as a valid JSON object following the exact structure specified above.
Your response must be ONLY valid JSON, nothing else.
"""
    
    try:
        print(f"   🔄 调用GPT-4o评估...")
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system", 
                    "content": "You are an expert CBT supervisor using CTRS-R. Output ONLY valid JSON."
                },
                {
                    "role": "user", 
                    "content": prompt
                }
            ],
            temperature=0.3,  # 低温度保证一致性
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        print(f"   ✅ 评估完成")
        return result
        
    except Exception as e:
        print(f"   ❌ 评估出错: {e}")
        return None

def evaluate_all_dialogs(csv_file):
    """
    评估CSV文件中的所有对话
    
    Args:
        csv_file: CSV文件路径
    
    Returns:
        pd.DataFrame: 包含评估结果的DataFrame
    """
    
    print("\n" + "=" * 70)
    print("CTRS-R 对话质量评估系统")
    print("=" * 70)
    
    # 读取CSV
    print(f"\n📂 读取文件: {csv_file}")
    df = pd.read_csv(csv_file, encoding='utf-8')
    print(f"✅ 找到 {len(df)} 个对话")
    
    # 显示列名
    print(f"\n列名: {list(df.columns)}")
    
    # 评估结果
    evaluations = []
    
    # 逐个评估
    for idx, row in df.iterrows():
        dialog_num = idx + 1
        print(f"\n{'='*70}")
        print(f"🔍 评估对话 {dialog_num}/{len(df)}")
        print(f"{'='*70}")
        print(f"治疗师特质: {row['therapist_p'][:50]}...")
        print(f"患者情况: {row['situation'][:50]}...")
        
        # 准备对话信息
        dialog_info = {
            'dialog_num': dialog_num,
            'therapist_p': row['therapist_p'],
            'situation': row['situation']
        }
        
        # 评估
        eval_result = evaluate_single_dialog(row['dialog_contents'], dialog_info)
        
        if eval_result:
            total_score = eval_result.get('total_score', 0)
            print(f"\n📊 总分: {total_score}/33")
            
            # 显示各维度分数
            if 'ctrs_evaluation' in eval_result:
                print("\n各维度分数:")
                for item in eval_result['ctrs_evaluation']:
                    item_name = item.get('item_name', 'Unknown')
                    score = item.get('score', 0)
                    print(f"  - {item_name}: {score}/3")
            
            evaluations.append({
                'dialog_num': dialog_num,
                'total_score': total_score,
                'evaluation_json': json.dumps(eval_result, ensure_ascii=False)
            })
        else:
            print(f"\n⚠️  评估失败")
            evaluations.append({
                'dialog_num': dialog_num,
                'total_score': None,
                'evaluation_json': None
            })
    
    # 创建结果DataFrame
    eval_df = pd.DataFrame(evaluations)
    
    # 合并原始数据和评估结果
    df['dialog_num'] = range(1, len(df) + 1)
    result_df = df.merge(eval_df, on='dialog_num', how='left')
    
    return result_df

def generate_summary_report(result_df):
    """生成评估摘要报告"""
    
    print("\n" + "=" * 70)
    print("📊 评估摘要报告")
    print("=" * 70)
    
    scores = result_df['total_score'].dropna()
    
    if len(scores) > 0:
        print(f"\n✅ 成功评估: {len(scores)}/{len(result_df)} 个对话")
        print(f"\n统计数据:")
        print(f"  平均分: {scores.mean():.2f}/33")
        print(f"  最高分: {scores.max():.0f}")
        print(f"  最低分: {scores.min():.0f}")
        print(f"  标准差: {scores.std():.2f}")
        
        # 质量分级
        print("\n质量分布:")
        excellent = len(scores[scores >= 28])
        good = len(scores[(scores >= 22) & (scores < 28)])
        acceptable = len(scores[(scores >= 16) & (scores < 22)])
        poor = len(scores[scores < 16])
        
        print(f"  ⭐⭐⭐ 优秀 (28-33分): {excellent} 个")
        print(f"  ⭐⭐  良好 (22-27分): {good} 个")
        print(f"  ⭐   合格 (16-21分): {acceptable} 个")
        print(f"  ⚠️   需改进 (<16分): {poor} 个")
        
        # 详细分数列表
        print("\n各对话详细分数:")
        print("-" * 70)
        for idx, row in result_df.iterrows():
            if pd.notna(row['total_score']):
                dialog_num = row['dialog_num']
                score = row['total_score']
                situation = row['situation'][:40]
                
                # 评级标记
                if score >= 28:
                    grade = "⭐⭐⭐"
                elif score >= 22:
                    grade = "⭐⭐"
                elif score >= 16:
                    grade = "⭐"
                else:
                    grade = "⚠️"
                
                print(f"  对话 {dialog_num:2d}: {score:2.0f}/33 {grade} | {situation}...")
        
        # 质量建议
        print("\n💡 质量建议:")
        if scores.mean() >= 22:
            print("  ✅ 整体质量良好，符合专业标准！")
        elif scores.mean() >= 16:
            print("  ⚠️  整体质量合格，但有改进空间。")
            print("     建议：增加对话轮数，强化CBT技术应用")
        else:
            print("  ❌ 整体质量需要改进。")
            print("     建议：")
            print("     1. 增加max_turns到12-15")
            print("     2. 在therapist persona中强调CBT结构")
            print("     3. 确保包含议程设定和行动计划")
    else:
        print("\n⚠️  没有有效的评估分数")

def main():
    """主函数"""
    
    # 输入文件
    input_file = 'data/generated_dialogs.csv'  # 你的CSV文件
    
    # 检查文件
    if not os.path.exists(input_file):
        print(f"❌ 找不到文件: {input_file}")
        print("请确保CSV文件在当前目录！")
        return
    
    # 检查评估标准文件
    eval_file = 'data/evaluation_instructions.txt'
    if not os.path.exists(eval_file):
        print(f"❌ 找不到评估标准文件: {eval_file}")
        return
    
    # 评估所有对话
    print("\n🚀 开始评估...")
    result_df = evaluate_all_dialogs(input_file)
    
    # 生成报告
    generate_summary_report(result_df)
    
    # 保存结果
    print("\n" + "=" * 70)
    print("💾 保存结果...")
    
    # 保存带评分的CSV
    output_csv = 'dialogs_evaluated.csv'
    result_df.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"✅ CSV已保存: {output_csv}")
    
    # 保存详细JSON报告
    json_output = 'SDG_evaluation_report.json'
    evaluations = []
    for _, row in result_df.iterrows():
        if pd.notna(row['evaluation_json']):
            eval_data = json.loads(row['evaluation_json'])
            eval_data['dialog_num'] = int(row['dialog_num'])
            eval_data['situation'] = row['situation']
            evaluations.append(eval_data)
    
    with open(json_output, 'w', encoding='utf-8') as f:
        json.dump(evaluations, f, ensure_ascii=False, indent=2)
    print(f"✅ JSON已保存: {json_output}")
    
    print("\n" + "=" * 70)
    print("✨ 评估完成！")
    print("=" * 70)
    
    # 估算成本
    print("\n💰 成本估算:")
    num_dialogs = len(result_df)
    estimated_cost = num_dialogs * 0.05  # 每个对话约$0.05
    print(f"   评估了 {num_dialogs} 个对话")
    print(f"   预计花费: ~${estimated_cost:.2f} USD")

if __name__ == "__main__":
    main()
