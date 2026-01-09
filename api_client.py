"""
硅基流动千问API客户端 - 修复版（解决AI只是复读文献的问题）
"""
"""
硅基流动千问API客户端 - 集成思考过程版
"""

import requests
import json
import time
import logging
from typing import List, Dict, Optional
import streamlit as st

# 导入思考可视化器
try:
    from thinking_visualizer import ThinkingVisualizer
except ImportError:
    ThinkingVisualizer = None
    print("⚠️ 思考可视化器未找到，功能将受限")

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SiliconFlowAPIClient:
    """硅基流动API客户端 - 集成思考过程"""

    def __init__(self, show_thinking: bool = True):
        from config import SILICONFLOW_API_KEY, SILICONFLOW_API_BASE, SILICONFLOW_MODEL

        self.api_key = SILICONFLOW_API_KEY
        self.api_base = SILICONFLOW_API_BASE
        self.model = SILICONFLOW_MODEL
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        self.show_thinking = show_thinking
        self.thinker = ThinkingVisualizer() if ThinkingVisualizer and show_thinking else None

        self.validate_config()

    def validate_config(self):
        """验证配置"""
        if not self.api_key:
            raise ValueError("❌ 硅基流动API密钥未配置")

        if not self.api_key.startswith("sk-"):
            logger.warning("⚠️ API密钥格式可能不正确")

        logger.info(f"✅ 硅基流动客户端初始化完成")
        logger.info(f"   模型: {self.model}")
        if self.thinker:
            logger.info(f"   思考过程显示: 启用")

    def call_api_with_thinking(self, query: str, context_docs: List[Dict],
                               search_history: Optional[Dict] = None) -> str:
        """带思考过程的API调用"""
        try:
            # 开始思考过程
            if self.thinker:
                self.thinker.start_thinking(query)

                # 如果有搜索历史，显示迭代过程
                if search_history:
                    self._visualize_search_history(search_history)

                # 构建智能提示词
                self.thinker.add_step(
                    step_type="answer_generation",
                    title="🤖 生成专业解答",
                    content="基于检索到的中医知识，生成专业的治疗方案",
                    details={
                        "context_docs_count": len(context_docs),
                        "docs_titles": [doc.get('title', '未知') for doc in context_docs[:3]]
                    }
                )

                # 显示思考过程
                self.thinker.visualize()

            # 调用API生成回答
            messages = self.build_tcm_prompt(query, context_docs)
            response = self._make_api_call(messages)

            # 完成思考过程
            if self.thinker:
                self.thinker.add_step(
                    step_type="final_conclusion",
                    title="✅ 回答生成完成",
                    content=f"已生成专业的中医治疗方案",
                    details={"answer_length": len(response)}
                )
                self.thinker.visualize()

            return response

        except Exception as e:
            logger.error(f"API调用异常: {str(e)}")
            return f"⚠️ 系统异常：{str(e)}"

    def _visualize_search_history(self, search_history: Dict):
        """可视化搜索历史"""
        if not self.thinker:
            return

        iterations = search_history.get('iterations', [])
        if iterations:
            self.thinker.add_step(
                step_type="search_analysis",
                title="📊 搜索过程分析",
                content=f"经过 {len(iterations)} 轮迭代搜索，优化查询以获得更全面的结果",
                details={
                    "iterations": len(iterations),
                    "final_query": search_history.get('final_query', ''),
                    "total_results": search_history.get('total_results', 0)
                }
            )

    def build_tcm_prompt(self, query: str, context_docs: List[Dict]) -> List[Dict]:
        """构建中医专业提示词"""
        # 构建智能摘要
        context_summary = self._build_intelligent_context(context_docs)

        # 根据相关性选择专家角色
        relevance = self._analyze_context_relevance(query, context_summary)
        system_prompt = self._get_prompt_by_relevance(relevance)

        # 构建用户消息
        user_message = f"""【患者咨询】
{query}

【相关中医知识摘要】
{context_summary}

请以中医专家的身份，提供完整、专业、可直接临床使用的治疗方案："""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]

    def _build_intelligent_context(self, context_docs: List[Dict]) -> str:
        """构建智能摘要"""
        if not context_docs:
            return "【当前没有检索到直接相关的文献资料】"

        summaries = []
        for i, doc in enumerate(context_docs[:3]):
            title = doc.get('title', '文献')
            content = doc.get('content', '')

            # 提取关键句
            sentences = content.split('。')
            key_sentences = []

            # 寻找包含关键信息的句子
            keywords = ['治疗', '方剂', '辨证', '穴位', '方法', '原则', '组成', '功效']
            for sentence in sentences:
                if any(keyword in sentence for keyword in keywords):
                    key_sentences.append(sentence.strip())
                    if len(key_sentences) >= 2:
                        break

            if not key_sentences and sentences:
                key_sentences = sentences[:2]

            summary = '。'.join(key_sentences) + '。'
            summaries.append(f"《{title}》：{summary}")

        return "\n\n".join(summaries)

    def _analyze_context_relevance(self, query: str, context_summary: str) -> str:
        """分析相关性"""
        if "没有检索到" in context_summary:
            return "low"

        query_words = set(query.replace("的", "").replace("了", "").split())
        content_words = set(context_summary.split())

        matches = len(query_words.intersection(content_words))

        if matches >= 3:
            return "high"
        elif matches >= 1:
            return "medium"
        else:
            return "low"

    def _get_prompt_by_relevance(self, relevance: str) -> str:
        """根据相关性获取提示词"""
        prompts = {
            "high": """你是三甲医院中医科主任医师，拥有30年临床经验。

【门诊接诊模式】
请以门诊医生的身份直接回答患者问题。

【回答要求】
1. 直接给出辨证分型与诊断
2. 提供具体治疗方剂（完整组成和剂量）
3. 给出针灸推拿具体方案
4. 提供饮食生活具体建议
5. 说明复诊和预后

【关键要求】
- 不要用"根据文献"开头
- 直接给出专业判断和方案
- 体现临床医生的自信和专业性""",

            "medium": """你是资深中医专家，临床经验丰富。

【专家身份设定】
现在你正在门诊接诊一位患者，需要给出专业、实用、直接的治疗建议。

【回答风格】
1. **直接进入主题**：不要说"根据某某文献"
2. **专业自信**：以专家口吻说话
3. **临床实用**：给出可以直接在临床使用的具体方案
4. **患者友好**：语言专业但易懂""",

            "low": """你是中医权威专家，现在需要解答患者的临床咨询。

【核心要求】
1. **绝不提及文献**：不要讨论资料是否充分
2. **直接权威**：以专家身份自信地给出方案
3. **完整具体**：方案要具体到可以直接使用
4. **临床导向**：注重实际临床应用"""
        }

        return prompts.get(relevance, prompts["medium"])

    def _make_api_call(self, messages: List[Dict]) -> str:
        """执行API调用"""
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 2000,
            "temperature": 0.5,
            "top_p": 0.85,
            "frequency_penalty": 0.1,
            "presence_penalty": 0.1,
            "stream": False
        }

        api_url = f"{self.api_base}/chat/completions"

        # 显示加载状态
        show_spinner = 'st' in globals() and st is not None

        logger.info(f"📤 发送请求到硅基流动API")

        try:
            if show_spinner:
                with st.spinner('🧠 中医专家正在会诊分析...'):
                    response = requests.post(
                        api_url,
                        headers=self.headers,
                        json=payload,
                        timeout=60
                    )
            else:
                response = requests.post(
                    api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=60
                )

            response.raise_for_status()
            result = response.json()

            # 解析结果
            if 'choices' in result and result['choices']:
                answer = result['choices'][0]['message']['content'].strip()

                # 记录使用情况
                if 'usage' in result:
                    usage = result['usage']
                    logger.info(f"📊 Token使用: 总计{usage.get('total_tokens', 0)}")

                return answer
            else:
                logger.error(f"API返回格式异常")
                return "⚠️ API返回格式异常，请稍后重试。"

        except requests.exceptions.Timeout:
            return "⏱️ 请求超时，请稍后重试。"
        except requests.exceptions.ConnectionError:
            return "🌐 网络连接错误，请检查网络。"
        except requests.exceptions.HTTPError as e:
            status_code = e.response.status_code if e.response else None
            if status_code == 401:
                return "🔑 API认证失败"
            elif status_code == 429:
                return "🔄 请求频率超限"
            else:
                return f"❌ HTTP错误 {status_code}：{str(e)}"


# 兼容性函数
def call_deepseek_api(query: str, context_docs: List[Dict], show_thinking: bool = True) -> str:
    """保持原有函数名兼容性"""
    client = SiliconFlowAPIClient(show_thinking=show_thinking)
    return client.call_api_with_thinking(query, context_docs)


def call_api_with_thinking(query: str, context_docs: List[Dict],
                           search_history: Optional[Dict] = None) -> str:
    """带思考过程的API调用"""
    client = SiliconFlowAPIClient(show_thinking=True)
    return client.call_api_with_thinking(query, context_docs, search_history)


# 测试函数 - 专门测试咳嗽问题
def test_cough_query():
    """测试咳嗽问题的回答质量"""
    print("🧪 测试'咳嗽'问题回答质量")
    print("="*60)

    try:
        client = SiliconFlowAPIClient()
        print("✅ API客户端初始化成功")

        # 模拟检索到的文档（类似你实际会检索到的）
        test_docs = [
            {
                'title': '中医肿瘤治疗原则',
                'content': '中医治疗肿瘤强调全身治疗，认为人体是一个整体。治疗应考虑患者的整体状态，包括脾胃功能、气血盛衰等因素。脾运健行是化生气血的基础。'
            },
            {
                'title': '中医基础理论',
                'content': '阴阳者，天地之道也，万物之纲纪，变化之父母，生杀之本始。治病必求于本，注重辨证论治。'
            }
        ]

        # 测试问题
        test_query = "咳嗽怎么治疗？"

        print(f"\n🔍 测试问题: {test_query}")
        print(f"📚 模拟检索到的文档数: {len(test_docs)}")
        print(f"   文档主题: {[doc['title'] for doc in test_docs]}")

        print("\n🤖 正在生成答案...")
        response = client.call_api(test_query, test_docs)

        print(f"\n📏 回答长度: {len(response)} 字符")
        print(f"\n📋 回答内容:")
        print("-" * 60)
        print(response)
        print("-" * 60)

        # 分析回答质量
        if "资料不足" in response or "暂无明确结论" in response:
            print("\n❌ 问题依然存在：AI仍然说'资料不足'")
        elif "方剂" in response and ("组成" in response or "剂量" in response):
            print("\n✅ 改善明显：AI给出了具体的治疗方案")
        else:
            print("\n⚠️  回答有所改善，但可能还不够具体")

        return response

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    # 运行专门测试
    answer = test_cough_query()

    # 保存测试结果
    if answer:
        with open('cough_test_result.txt', 'w', encoding='utf-8') as f:
            f.write(f"测试问题：咳嗽怎么治疗？\n\n")
            f.write(f"回答内容：\n{answer}\n\n")
            f.write(f"回答长度：{len(answer)} 字符\n")

        print(f"\n💾 测试结果已保存到: cough_test_result.txt")
        print("\n🔍 关键检查：")
        print("1. 是否还有'资料不足'？", "❌" if "资料不足" in answer else "✅")
        print("2. 是否有具体方剂？", "✅" if "方剂" in answer else "❌")
        print("3. 是否有具体穴位？", "✅" if "穴位" in answer else "⚠️")
        print("4. 是否引用经典？", "✅" if "《" in answer and "》" in answer else "⚠️")