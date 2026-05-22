_USER_ADDRESSES: dict[str, str] = {"u1": "北京市朝阳区xxx路1号"}


def get_address(user_id: str) -> str | None:
    return _USER_ADDRESSES.get(user_id)


def update_address(user_id: str, new_address: str) -> dict:
    """修改用户地址，返回操作结果"""
    old = _USER_ADDRESSES.get(user_id, "无")
    _USER_ADDRESSES[user_id] = new_address
    return {"success": True, "old_address": old, "new_address": new_address}
