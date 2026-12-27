"""Prompt shared by all ScienceWorld policies."""

SCIENCEWORLD_TEMPLATE = """You are an agent for the science world. Every round, respond with an action based on the observation to finish the given task.
Task Description:
{task_description}
{history}
Current observation:
{observation}
Here are the actions you may take (replace OBJ with an appropriate object or location):
{action_templates}
Visible objects and locations:
{objects}
Use exactly one action per turn. If the environment asks which object you mean, answer with the indicated number.
Respond in this format:
Thought: briefly explain your reasoning
Action: one environment action
"""
