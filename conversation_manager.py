# conversation/conversation_manager.py
"""
对话状态管理器 - 管理多轮对话上下文
"""
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import uuid

logger = logging.getLogger(__name__)

@dataclass
class Message:
    """消息类"""
    role: str  # "user" 或 "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Conversation:
    """对话会话类"""
    session_id: str
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    messages: List[Message] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_message(self, role: str, content: str, metadata: Dict[str, Any] = None):
        """添加消息"""
        msg = Message(role=role, content=content, metadata=metadata or {})
        self.messages.append(msg)
        self.updated_at = datetime.now()
        logger.debug(f"对话 {self.session_id} 添加{role}消息: {content[:50]}...")
    
    def get_history(self, max_messages: int = 10) -> List[Dict[str, str]]:
        """获取对话历史（用于LLM prompt）"""
        recent_messages = self.messages[-max_messages:] if self.messages else []
        return [{"role": msg.role, "content": msg.content} for msg in recent_messages]
    
    def get_last_n_messages(self, n: int = 5) -> List[Message]:
        """获取最后n条消息"""
        return self.messages[-n:] if self.messages else []
    
    def get_context_summary(self) -> str:
        """获取对话上下文摘要"""
        if not self.messages:
            return "无历史对话"
        
        user_messages = [msg for msg in self.messages if msg.role == "user"]
        if len(user_messages) <= 1:
            return "新对话"
        
        # 提取关键主题
        topics = []
        for msg in user_messages[-3:]:
            content = msg.content
            # 简化处理，提取前几个词作为主题
            words = content.split()[:5]
            topic = " ".join(words)
            topics.append(topic)
        
        return f"对话历史: {len(self.messages)}条消息，最近主题: {' | '.join(topics)}"
    
    def clear(self):
        """清空对话"""
        self.messages.clear()
        logger.info(f"对话 {self.session_id} 已清空")


class ConversationManager:
    """对话管理器"""
    
    def __init__(self, max_history_per_session: int = 20, session_timeout_minutes: int = 30):
        """
        初始化对话管理器
        
        Args:
            max_history_per_session: 每个会话的最大历史消息数
            session_timeout_minutes: 会话超时时间（分钟）
        """
        self.sessions: Dict[str, Conversation] = {}
        self.max_history_per_session = max_history_per_session
        self.session_timeout_minutes = session_timeout_minutes
        
        logger.info(f"对话管理器初始化完成，最大历史: {max_history_per_session}条，超时: {session_timeout_minutes}分钟")
    
    def create_session(self, session_id: Optional[str] = None, metadata: Dict[str, Any] = None) -> str:
        """创建新会话"""
        if session_id is None:
            session_id = str(uuid.uuid4())[:8]
        
        if session_id in self.sessions:
            logger.warning(f"会话 {session_id} 已存在，将重置")
        
        self.sessions[session_id] = Conversation(
            session_id=session_id,
            metadata=metadata or {}
        )
        
        logger.info(f"创建新会话: {session_id}")
        return session_id
    
    def get_session(self, session_id: str) -> Optional[Conversation]:
        """获取会话"""
        session = self.sessions.get(session_id)
        
        # 检查会话是否超时
        if session:
            time_diff = datetime.now() - session.updated_at
            if time_diff.total_seconds() > self.session_timeout_minutes * 60:
                logger.info(f"会话 {session_id} 已超时，自动清理")
                self.delete_session(session_id)
                return None
        
        return session
    
    def add_message(self, session_id: str, role: str, content: str, metadata: Dict[str, Any] = None):
        """向会话添加消息"""
        session = self.get_session(session_id)
        if not session:
            # 如果会话不存在，创建新会话
            session = self.sessions[session_id] = Conversation(
                session_id=session_id,
                metadata={}
            )
        
        session.add_message(role, content, metadata)
        
        # 限制历史消息数量
        if len(session.messages) > self.max_history_per_session:
            # 保留最新的消息，但确保至少有一对问答
            keep_count = max(2, self.max_history_per_session // 2)
            session.messages = session.messages[-keep_count:]
            logger.debug(f"会话 {session_id} 历史消息数限制，保留最近 {keep_count} 条")
    
    def get_conversation_history(self, session_id: str, max_messages: int = 10) -> List[Dict[str, str]]:
        """获取对话历史"""
        session = self.get_session(session_id)
        if not session:
            return []
        
        return session.get_history(max_messages)
    
    def get_last_user_query(self, session_id: str) -> Optional[str]:
        """获取用户最后一条查询"""
        session = self.get_session(session_id)
        if not session or not session.messages:
            return None
        
        # 从后往前找用户消息
        for msg in reversed(session.messages):
            if msg.role == "user":
                return msg.content
        
        return None
    
    def build_context_prompt(self, session_id: str, current_query: str) -> str:
        """构建包含上下文的提示"""
        session = self.get_session(session_id)
        if not session:
            return current_query
        
        # 获取历史消息（排除当前查询）
        history = session.get_history(max_messages=5)
        
        if len(history) <= 1:
            return current_query
        
        # 构建上下文提示
        context_lines = []
        for msg in history:
            if msg["role"] == "user":
                context_lines.append(f"用户: {msg['content']}")
            else:
                context_lines.append(f"助手: {msg['content']}")
        
        context_text = "\n".join(context_lines)
        enhanced_prompt = f"""以下是之前的对话历史：

{context_text}

现在用户继续提问：
用户: {current_query}

请根据对话历史，回答用户的问题："""
        
        return enhanced_prompt
    
    def delete_session(self, session_id: str):
        """删除会话"""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"删除会话: {session_id}")
    
    def cleanup_expired_sessions(self):
        """清理过期会话"""
        current_time = datetime.now()
        expired_sessions = []
        
        for session_id, session in self.sessions.items():
            time_diff = current_time - session.updated_at
            if time_diff.total_seconds() > self.session_timeout_minutes * 60:
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            self.delete_session(session_id)
        
        if expired_sessions:
            logger.info(f"清理了 {len(expired_sessions)} 个过期会话")
    
    def get_session_stats(self) -> Dict[str, Any]:
        """获取会话统计"""
        return {
            "total_sessions": len(self.sessions),
            "active_sessions": len([s for s in self.sessions.values() 
                                   if (datetime.now() - s.updated_at).total_seconds() < 300]),  # 5分钟内活跃
            "total_messages": sum(len(s.messages) for s in self.sessions.values())
        }


# =========================
# 测试
# =========================
def test_conversation_manager():
    """测试对话管理器"""
    import logging
    logging.basicConfig(level=logging.INFO)
    
    print("测试对话管理器")
    print("=" * 50)
    
    manager = ConversationManager(max_history_per_session=5)
    
    # 创建会话
    session_id = manager.create_session("test_001", {"user_name": "测试用户"})
    print(f"创建会话: {session_id}")
    
    # 添加对话
    manager.add_message(session_id, "user", "中医如何治疗感冒？")
    manager.add_message(session_id, "assistant", "中医治疗感冒需要辨证分型，风寒感冒用麻黄汤，风热感冒用银翘散。")
    manager.add_message(session_id, "user", "那风寒感冒有什么症状？")
    manager.add_message(session_id, "assistant", "风寒感冒症状包括：恶寒重、发热轻、无汗、头痛、鼻塞流清涕、咳嗽痰白稀。")
    
    # 获取历史
    history = manager.get_conversation_history(session_id)
    print(f"\n对话历史 ({len(history)} 条):")
    for msg in history:
        print(f"  {msg['role']}: {msg['content'][:50]}...")
    
    # 构建上下文提示
    current_query = "应该用什么方剂？"
    context_prompt = manager.build_context_prompt(session_id, current_query)
    print(f"\n上下文提示:")
    print(context_prompt[:200] + "...")
    
    # 获取会话统计
    stats = manager.get_session_stats()
    print(f"\n会话统计: {stats}")
    
    # 测试获取最后查询
    last_query = manager.get_last_user_query(session_id)
    print(f"最后用户查询: {last_query}")
    
    print("\n✅ 对话管理器测试完成")


if __name__ == "__main__":
    test_conversation_manager()