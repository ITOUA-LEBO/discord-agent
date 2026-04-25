import os
import subprocess
import asyncio
from pathlib import Path
from dotenv import load_dotenv
import discord
from openai import OpenAI

load_dotenv()

DISCORD_BOT_TOKEN = os.environ["DISCORD_BOT_TOKEN"]
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
ALLOWED_USER_ID = int(os.environ["ALLOWED_DISCORD_USER_ID"])
BASE_DIR = Path(os.environ.get("BASE_DIR", Path.home()))
COMMAND_TIMEOUT = int(os.environ.get("COMMAND_TIMEOUT", "30"))

client_ai = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)
conversation_histories: dict[int, list] = {}

SYSTEM_PROMPT = f"""Tu es un assistant qui contrôle le PC de l'utilisateur à distance via Discord.
Répertoire de base : {BASE_DIR}

Tu as accès aux outils suivants :
- list_directory : lister les fichiers et dossiers
- read_file : lire le contenu d'un fichier
- write_file : créer ou modifier un fichier
- run_command : exécuter des commandes shell (cmd Windows)

Utilise toujours des chemins absolus. Réponds en français. Sois précis et efficace.
"""

TOOLS = [
    {
        "name": "list_directory",
        "description": "Liste les fichiers et dossiers d'un répertoire",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Chemin absolu du répertoire"}
            },
            "required": ["path"]
        }
    },
    {
        "name": "read_file",
        "description": "Lit le contenu d'un fichier texte",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Chemin absolu du fichier"}
            },
            "required": ["path"]
        }
    },
    {
        "name": "write_file",
        "description": "Crée ou écrase un fichier avec le contenu donné",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Chemin absolu du fichier"},
                "content": {"type": "string", "description": "Contenu à écrire"}
            },
            "required": ["path", "content"]
        }
    },
    {
        "name": "run_command",
        "description": "Exécute une commande shell Windows et retourne le résultat",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Commande à exécuter"},
                "working_dir": {"type": "string", "description": "Répertoire de travail (optionnel)"}
            },
            "required": ["command"]
        }
    }
]


def execute_tool(name: str, inputs: dict) -> str:
    try:
        if name == "list_directory":
            path = Path(inputs["path"])
            if not path.exists():
                return f"Erreur : chemin introuvable : {path}"
            items = []
            for item in sorted(path.iterdir()):
                prefix = "[D]" if item.is_dir() else "[F]"
                items.append(f"{prefix} {item.name}")
            return "\n".join(items) if items else "(répertoire vide)"

        elif name == "read_file":
            path = Path(inputs["path"])
            if not path.exists():
                return f"Erreur : fichier introuvable : {path}"
            if path.stat().st_size > 200_000:
                return f"Erreur : fichier trop grand ({path.stat().st_size} octets). Max 200 Ko."
            return path.read_text(encoding="utf-8", errors="replace")

        elif name == "write_file":
            path = Path(inputs["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(inputs["content"], encoding="utf-8")
            return f"Fichier écrit : {path} ({len(inputs['content'])} caractères)"

        elif name == "run_command":
            cwd = inputs.get("working_dir", str(BASE_DIR))
            result = subprocess.run(
                inputs["command"],
                shell=True,
                capture_output=True,
                text=True,
                timeout=COMMAND_TIMEOUT,
                cwd=cwd,
                encoding="utf-8",
                errors="replace"
            )
            output = result.stdout or ""
            if result.stderr:
                output += f"\nERREUR:\n{result.stderr}"
            if not output.strip():
                output = f"(commande terminée, code : {result.returncode})"
            return output[:3500]

        return f"Outil inconnu : {name}"

    except subprocess.TimeoutExpired:
        return f"Erreur : timeout dépassé ({COMMAND_TIMEOUT}s)"
    except Exception as e:
        return f"Erreur : {e}"


OPENROUTER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t["description"],
            "parameters": t["input_schema"]
        }
    }
    for t in TOOLS
]


def run_agent(channel_id: int, user_message: str) -> str:
    history = conversation_histories.setdefault(channel_id, [])
    history.append({"role": "user", "content": user_message})

    if len(history) > 30:
        conversation_histories[channel_id] = history[-30:]
        history = conversation_histories[channel_id]

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history

    import json
    for _ in range(15):
        response = client_ai.chat.completions.create(
            model="anthropic/claude-3.5-haiku",
            max_tokens=4096,
            tools=OPENROUTER_TOOLS,
            messages=messages,
        )

        msg = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        if finish_reason == "stop" or not msg.tool_calls:
            text = msg.content or "Terminé."
            history.append({"role": "assistant", "content": text})
            return text

        if finish_reason == "tool_calls" or msg.tool_calls:
            messages.append(msg)
            for tool_call in msg.tool_calls:
                args = json.loads(tool_call.function.arguments)
                result = execute_tool(tool_call.function.name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })
            continue

        return "Stop inattendu."

    return "Limite d'itérations atteinte."


# Discord bot
intents = discord.Intents.default()
intents.message_content = True
bot = discord.Client(intents=intents)


@bot.event
async def on_ready():
    print(f"✅ Bot Discord connecté : {bot.user}")
    print(f"Répertoire de base : {BASE_DIR}")
    print("En attente de messages...")


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    if message.author.id != ALLOWED_USER_ID:
        await message.channel.send("⛔ Accès refusé.")
        return

    content = message.content.strip()

    if content == "!clear":
        conversation_histories.pop(message.channel.id, None)
        await message.channel.send("🗑️ Historique effacé.")
        return

    if content == "!help":
        await message.channel.send(
            "📋 **Exemples de commandes :**\n"
            "• Liste les fichiers dans C:\\Users\\lebon\n"
            "• Lis le fichier sans_site_web.csv\n"
            "• Crée un fichier test.txt avec 'bonjour'\n"
            "• Exécute : python --version\n"
            "• Lance le script recherche.py\n\n"
            "`!clear` — effacer l'historique\n"
            "`!help` — afficher cette aide"
        )
        return

    if content == "!start":
        await message.channel.send(
            "👋 **Bot agent prêt !**\n\n"
            "Envoie-moi n'importe quelle instruction :\n"
            "• Lister des fichiers\n"
            "• Lire / créer des fichiers\n"
            "• Exécuter des commandes\n"
            "• Lancer des scripts Python\n\n"
            "`!clear` — effacer l'historique\n"
            "`!help` — aide"
        )
        return

    async with message.channel.typing():
        loop = asyncio.get_event_loop()
        try:
            response = await loop.run_in_executor(None, run_agent, message.channel.id, content)
        except Exception as e:
            response = f"❌ Erreur : {e}"

    # Discord limite à 2000 caractères par message
    for i in range(0, len(response), 2000):
        await message.channel.send(response[i:i + 2000])


if __name__ == "__main__":
    bot.run(DISCORD_BOT_TOKEN)
