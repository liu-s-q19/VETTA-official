"""Parse one textual ScienceWorld action per generated response."""

import re


def scienceworld_projection(responses):
    actions, valid = [], []
    for response in responses:
        matches = re.findall(r"<action>(.*?)</action>", response, flags=re.IGNORECASE | re.DOTALL)
        if len(matches) == 1:
            action = matches[0].strip()
        elif not matches:
            # AgentGym's ScienceWorld client uses a ReAct response with an
            # `Action:` segment. The simulator performs the final admissibility
            # check against the actions available in the current state.
            action_matches = re.findall(r"(?im)^\s*Action\s*:\s*(.*?)\s*$", response)
            action = action_matches[0].strip() if len(action_matches) == 1 else ""
        else:
            action = ""
        action = " ".join(action.split()).lower()
        formatted = bool(action) and len(matches) <= 1 and re.search(
            r"[\u4e00-\u9fff]", action
        ) is None
        actions.append(action)
        valid.append(formatted)
    return actions, valid
