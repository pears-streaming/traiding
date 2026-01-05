# =====================================================
# IMPORTS
# =====================================================
import discord
from discord.ext import commands, tasks
import yfinance as yf
import pandas as pd
import json
import os
import logging
from datetime import datetime
import asyncio
import requests
import numpy as np
from dotenv import load_dotenv

# =====================================================
# ENVIRONMENT VARIABLES
# =====================================================
load_dotenv()
DISCORD_TOKEN = os.environ.get("DISCORD_TOKEN")
AUTHORIZED_USER_ID = int(os.environ.get("AUTHORIZED_USER_ID", 0))
CONTROL_CHANNEL_ID = int(os.environ.get("CONTROL_CHANNEL_ID", 0))

# =====================================================
# CONFIGURATION
# =====================================================
DISCORD_WEBHOOK = os.environ.get("DISCORD_WEBHOOK", "")
FEAR_GREED_API_URL = "https://api.alternative.me/fng/"
RISK_PER_TRADE = 0.02             # % du capital par trade
STOP_LOSS_MULTIPLIER = 0.05       # Stop loss initial
TAKE_PROFIT_MULTIPLIER = 0.10     # Take profit initial
SCORE_THRESHOLD = 0.5             # Seuil pour signal achat/vente
PAPER_TRADING = True               # True = simulation, False = réel (broker)
MAX_POSITIONS_PER_SCAN = 5         # Limite d'actions à acheter par scan

# =====================================================
# LOGGING
# =====================================================
logging.basicConfig(filename='trading_bot.log', level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s - %(message)s')

# =====================================================
# FILES
# =====================================================
CAPITAL_FILE = "capital.json"
PORTFOLIO_FILE = "portfolio.json"
HISTORY_FILE = "trades_history.json"
BACKTEST_REPORT_FILE = "backtest_report.json"

# =====================================================
# LOCK POUR THREAD-SAFETY
# =====================================================
json_lock = asyncio.Lock()

# =====================================================
# INITIALISATION DES FICHIERS
# =====================================================
def init_files():
    """Crée les fichiers JSON nécessaires si inexistants"""
    for file, default in [
        (CAPITAL_FILE, {"capital": 10000.0}),
        (PORTFOLIO_FILE, {"positions": []}),
        (HISTORY_FILE, {"trades": []}),
        (BACKTEST_REPORT_FILE, {})
    ]:
        if not os.path.exists(file):
            with open(file, "w") as f:
                json.dump(default, f, indent=4)

init_files()

# =====================================================
# MARKET DATA
# =====================================================
class MarketData:
    """Classe pour récupérer les données financières via yfinance"""
    def get_price(self, symbol):
        try:
            data = yf.Ticker(symbol).history(period="1d")
            return float(data["Close"].iloc[-1]) if not data.empty else None
        except Exception as e:
            logging.error(f"Erreur récupération prix {symbol}: {e}")
            return None

    def get_history(self, symbol, period="6mo"):
        try:
            return yf.Ticker(symbol).history(period=period)
        except Exception as e:
            logging.error(f"Erreur récupération historique {symbol}: {e}")
            return None

# =====================================================
# INDICATORS
# =====================================================
def sma(series, window): return series.rolling(window).mean()
def rsi(series, period=14):
    delta = series.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain, avg_loss = gain.rolling(period).mean(), loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))
def macd(series, fast=12, slow=26, signal=9):
    ema_fast, ema_slow = series.ewm(span=fast).mean(), series.ewm(span=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal).mean()
    return macd_line, signal_line, macd_line - signal_line
def bollinger_bands(series, window=20, num_std=2):
    sma_val, std = sma(series, window), series.rolling(window).std()
    return sma_val + (std * num_std), sma_val, sma_val - (std * num_std)
def volatility(series): return series.pct_change().std() * np.sqrt(252)

# =====================================================
# FEAR & GREED / TWITTER PLACEHOLDER
# =====================================================
def fear_greed_index():
    """Retourne la valeur Fear & Greed (0-100)"""
    try:
        data = requests.get(FEAR_GREED_API_URL).json()
        return int(data['data'][0]['value'])
    except Exception as e:
        logging.error(f"Erreur Fear & Greed: {e}")
        return 50

def twitter_sentiment(symbol):
    """Placeholder pour analyse de sentiment via Twitter"""
    return 0.6

# =====================================================
# SCORING SYSTEM
# =====================================================
def compute_score(symbol, market):
    """Calcule un score pour décider d'acheter ou vendre"""
    data = market.get_history(symbol)
    if data is None or len(data) < 50: return None
    close = data["Close"]
    sma20, sma50 = sma(close, 20), sma(close, 50)
    rsi_val = rsi(close).iloc[-1]
    macd_line, signal_line, _ = macd(close)
    upper_bb, _, lower_bb = bollinger_bands(close)
    vol = volatility(close)

    score = 0
    if sma20.iloc[-1] > sma50.iloc[-1]: score += 0.2
    if 40 < rsi_val < 60: score += 0.15
    elif rsi_val < 30: score += 0.1
    if macd_line.iloc[-1] > signal_line.iloc[-1]: score += 0.15
    if close.iloc[-1] < lower_bb.iloc[-1] * 1.05: score += 0.1

    score += min(vol * 10, 0.1) + twitter_sentiment(symbol) * 0.15 + (fear_greed_index() / 100) * 0.15
    return round(score, 2)

# =====================================================
# PORTFOLIO MANAGER
# =====================================================
class PortfolioManager:
    """Gère capital, positions et historique"""
    def __init__(self): self.cached_scores = {}

    async def get_capital(self):
        async with json_lock:
            return json.load(open(CAPITAL_FILE))["capital"]

    async def set_capital(self, value):
        async with json_lock:
            json.dump({"capital": round(value, 2)}, open(CAPITAL_FILE, "w"), indent=4)

    async def get_positions(self):
        async with json_lock:
            return json.load(open(PORTFOLIO_FILE))["positions"]

    async def add_position(self, symbol, qty, price, stop_loss, take_profit):
        """Ajoute une position dans le portefeuille"""
        async with json_lock:
            data = json.load(open(PORTFOLIO_FILE))
            data["positions"].append({
                "symbol": symbol, "quantity": qty, "entry_price": price,
                "stop_loss": stop_loss, "take_profit": take_profit,
                "timestamp": datetime.now().isoformat()
            })
            json.dump(data, open(PORTFOLIO_FILE, "w"), indent=4)
            logging.info(f"Position ajoutée: {symbol} Qty: {qty}")

    async def remove_position(self, symbol, exit_price):
        """Supprime une position et ajoute le trade à l'historique"""
        async with json_lock:
            data = json.load(open(PORTFOLIO_FILE))
            pos = next((p for p in data["positions"] if p["symbol"] == symbol), None)
            if pos:
                pnl = (exit_price - pos["entry_price"]) * pos["quantity"]
                history = json.load(open(HISTORY_FILE))
                history["trades"].append({
                    "symbol": symbol, "entry_price": pos["entry_price"],
                    "exit_price": exit_price, "quantity": pos["quantity"],
                    "pnl": pnl, "timestamp": datetime.now().isoformat()
                })
                json.dump(history, open(HISTORY_FILE, "w"), indent=4)
                data["positions"] = [p for p in data["positions"] if p["symbol"] != symbol]
                json.dump(data, open(PORTFOLIO_FILE, "w"), indent=4)
                logging.info(f"Position fermée: {symbol} PnL: {pnl}")
                return pnl
            return 0

    async def calculate_pnl(self, symbol, current_price):
        positions = await self.get_positions()
        pos = next((p for p in positions if p["symbol"] == symbol), None)
        return (current_price - pos["entry_price"]) * pos["quantity"] if pos else 0

    async def check_stop_loss_take_profit(self, market):
        """Vérifie toutes les positions pour SL/TP et renvoie les alertes à envoyer"""
        positions = await self.get_positions()
        alerts = []
        for pos in positions:
            price = market.get_price(pos["symbol"])
            if price:
                if price <= pos.get("stop_loss", 0):
                    pnl = await self.remove_position(pos["symbol"], price)
                    capital = await self.get_capital()
                    await self.set_capital(capital + (pos["quantity"] * price))
                    alerts.append(f"🛑 STOP LOSS: {pos['symbol']} PnL {pnl:.2f}$")
                elif price >= pos.get("take_profit", 0):
                    pnl = await self.remove_position(pos["symbol"], price)
                    capital = await self.get_capital()
                    await self.set_capital(capital + (pos["quantity"] * price))
                    alerts.append(f"🎉 TAKE PROFIT: {pos['symbol']} PnL {pnl:.2f}$")
        return alerts

# =====================================================
# DISCORD BOT
# =====================================================
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)
market = MarketData()
portfolio = PortfolioManager()

# =====================================================
# BACKGROUND TASK: CHECK POSITIONS
# =====================================================
@tasks.loop(minutes=5)
async def check_positions():
    """Vérifie les positions pour stop loss / take profit et envoie alertes"""
    alerts = await portfolio.check_stop_loss_take_profit(market)
    if alerts:
        channel = bot.get_channel(CONTROL_CHANNEL_ID)
        for alert in alerts:
            await channel.send(alert)

    # Met à jour les scores et envoie un message si score critique
    positions = await portfolio.get_positions()
    for pos in positions:
        score = compute_score(pos["symbol"], market)
        portfolio.cached_scores[pos["symbol"]] = score
        if score and score < SCORE_THRESHOLD:
            channel = bot.get_channel(CONTROL_CHANNEL_ID)
            await channel.send(f"⚠️ Score critique: {pos['symbol']} {score}")

# =====================================================
# HELPER: AUTHOR CHECK
# =====================================================
def check_author(ctx):
    """Vérifie si l'utilisateur est autorisé"""
    return ctx.author.id == AUTHORIZED_USER_ID

# =====================================================
# COMMANDES DISCORD
# =====================================================
@bot.command(name="show_portfolio")
async def show_portfolio(ctx):
    """Affiche le portefeuille avec PnL et score"""
    if ctx.channel.id != CONTROL_CHANNEL_ID or not check_author(ctx):
        return
    capital = await portfolio.get_capital()
    positions = await portfolio.get_positions()
    msg = f"💼 **PORTFOLIO**\n💰 Capital: {capital:.2f}$\n\n"
    if not positions:
        msg += "Aucune position."
    else:
        pos_with_pnl = []
        for p in positions:
            current_price = market.get_price(p["symbol"]) or p["entry_price"]
            pnl = await portfolio.calculate_pnl(p["symbol"], current_price)
            pos_with_pnl.append((p, pnl))
        pos_with_pnl.sort(key=lambda x: x[1], reverse=True)
        for p, pnl in pos_with_pnl:
            current_price = market.get_price(p["symbol"]) or p["entry_price"]
            pnl_pct = (pnl / (p["entry_price"] * p["quantity"])) * 100 if p["quantity"] > 0 else 0
            score = portfolio.cached_scores.get(p["symbol"], compute_score(p["symbol"], market)) or 0
            msg += f"{p['symbol']} | Qty: {p['quantity']:.4f} | Entry: {p['entry_price']:.2f} | Current: {current_price:.2f} | PnL: {pnl:.2f}$ ({pnl_pct:.2f}%) | Score: {score}\n"
    await ctx.send(msg)

@bot.command()
async def capital(ctx):
    """Affiche le capital disponible"""
    if ctx.channel.id != CONTROL_CHANNEL_ID or not check_author(ctx):
        return
    capital = await portfolio.get_capital()
    await ctx.send(f"💰 Capital: {capital:.2f}$")

@bot.command()
async def scan(ctx, symbol: str):
    """Scanne un symbole et affiche score, SMA, RSI, etc."""
    if ctx.channel.id != CONTROL_CHANNEL_ID or not check_author(ctx):
        return
    score = compute_score(symbol, market)
    price = market.get_price(symbol)
    if price is None:
        await ctx.send("❌ Symbole invalide.")
        return
    data = market.get_history(symbol)
    sma20 = sma(data["Close"], 20).iloc[-1]
    rsi_val = rsi(data["Close"]).iloc[-1]
    fg, tw = fear_greed_index(), twitter_sentiment(symbol)
    await ctx.send(f"📊 Analyse {symbol}\nPrix: {price:.2f}$\nScore: {score}\nSMA20: {sma20:.2f}\nRSI: {rsi_val:.2f}\nFear&Greed: {fg}\nTwitter sentiment: {tw}")

@bot.command()
async def buy(ctx, symbol: str, amount: float):
    """Simule un achat de <amount>$ d'une action"""
    if ctx.channel.id != CONTROL_CHANNEL_ID or not check_author(ctx):
        return
    capital = await portfolio.get_capital()
    price = market.get_price(symbol)
    if price is None:
        await ctx.send("❌ Symbole invalide.")
        return
    qty = amount / price
    stop_loss = price * (1 - STOP_LOSS_MULTIPLIER)
    take_profit = price * (1 + TAKE_PROFIT_MULTIPLIER)
    if qty * price > capital:
        await ctx.send("❌ Pas assez de capital pour cet achat.")
        return
    await portfolio.add_position(symbol, qty, price, stop_loss, take_profit)
    await portfolio.set_capital(capital - qty * price)
    await ctx.send(f"✅ Achat simulé: {symbol} Qty: {qty:.4f} à {price:.2f}$\nSL: {stop_loss:.2f}$ | TP: {take_profit:.2f}$")

@bot.command()
async def sell(ctx, symbol: str):
    """Simule la vente d'une position"""
    if ctx.channel.id != CONTROL_CHANNEL_ID or not check_author(ctx):
        return
    price = market.get_price(symbol)
    if price is None:
        await ctx.send("❌ Symbole invalide.")
        return
    pnl = await portfolio.remove_position(symbol, price)
    capital = await portfolio.get_capital()
    await portfolio.set_capital(capital + (price * pnl / (price or 1)))  # ajouter capital
    await ctx.send(f"💰 Vente simulée: {symbol} PnL: {pnl:.2f}$ | Prix: {price:.2f}$")

# =====================================================
# EVENT: ON READY
# =====================================================
@bot.event
async def on_ready():
    print(f"Bot connecté : {bot.user}")
    check_positions.start()

# =====================================================
# LANCEMENT DU BOT
# =====================================================
bot.run(DISCORD_TOKEN)

