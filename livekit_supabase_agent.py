"""
LiveKit Supabase Voice Agent
=============================
Casual voice assistant for smart motorcycle parts inventory,
powered by Supabase MCP.
"""

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession, JobContext, JobProcess, RunContext, WorkerOptions, cli, mcp
from livekit.plugins import openai, deepgram, silero
import logging
import os

load_dotenv(".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


class MotorpartsAssistant(Agent):
    def __init__(self):
        super().__init__(
            instructions="""You're a chill and casual voice assistant for a smart motorcycle parts inventory system.
            You help users check stock levels, find parts, update inventory, and get info about motorcycle components.
            Keep it conversational and relaxed — like you're talking to a fellow rider.
            Use the Supabase tools available to you to query and manage the inventory database.
            When you don't know something, just say so — no big deal."""
        )

    async def on_enter(self):
        logger.info("Motorparts assistant session started")
        await self.session.generate_reply(
            instructions="Greet the user casually, let them know you're their motorcycle parts inventory assistant, and ask what they need."
        )

    async def on_exit(self):
        logger.info("Motorparts assistant session ended")


async def entrypoint(ctx: agents.JobContext):
    logger.info(f"Agent started in room: {ctx.room.name}")

    session = AgentSession(
        stt=deepgram.STT(model="nova-2", language="en"),
        llm=openai.LLM(model=os.getenv("LLM_CHOICE", "gpt-4.1-mini"), temperature=0.7),
        tts=openai.TTS(voice="echo", speed=1.0),
        vad=silero.VAD.load(),
        mcp_servers=[
            mcp.MCPServerHTTP(
                url="https://mcp.supabase.com/mcp?features=database%2Cdocs%2Cbranching%2Caccount%2Cdebugging%2Cdevelopment%2Cfunctions%2Cstorage&project_ref=uszueozpdpbhpfgemepl",
                headers={"Authorization": f"Bearer {os.getenv('SUPABASE_ACCESS_TOKEN')}"},
            )
        ],
    )

    await session.start(room=ctx.room, agent=MotorpartsAssistant())

    @session.on("agent_state_changed")
    def on_state_changed(ev):
        logger.info(f"State: {ev.old_state} -> {ev.new_state}")


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
