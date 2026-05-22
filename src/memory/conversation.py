from langchain_core.messages import HumanMessage, AIMessage, BaseMessage


class ConversationStore:
    """管理多轮对话历史"""

    def __init__(self, max_turns: int = 20):
        self._store: dict[str, list[BaseMessage]] = {}
        self._max_turns = max_turns

    def get(self, conversation_id: str) -> list[BaseMessage]:
        return self._store.get(conversation_id, [])

    def append(self, conversation_id: str, role: str, content: str):
        msgs = self._store.setdefault(conversation_id, [])
        msg_class = HumanMessage if role == "user" else AIMessage
        msgs.append(msg_class(content=content))
        if len(msgs) > self._max_turns * 2:
            del msgs[:2]

    def clear(self, conversation_id: str):
        self._store.pop(conversation_id, None)


conversation_store = ConversationStore()
