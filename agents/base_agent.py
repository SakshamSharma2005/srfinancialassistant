"""
Base Agent — Common interface for all Vision-Agent agents.
"""
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AgentMessage:
    """A message in the agent communication chain."""
    sender: str
    content: Dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    message_type: str = "analysis"  # analysis, request, response, synthesis


@dataclass
class AgentReport:
    """A structured report from an agent's analysis."""
    agent_name: str
    agent_role: str
    company: str
    summary: str
    confidence: float
    signal: str  # bullish, bearish, neutral
    details: Dict[str, Any]
    recommendations: List[str]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent": self.agent_name,
            "role": self.agent_role,
            "company": self.company,
            "summary": self.summary,
            "confidence": self.confidence,
            "signal": self.signal,
            "details": self.details,
            "recommendations": self.recommendations,
            "timestamp": self.timestamp,
        }


class BaseAgent(ABC):
    """Base class for all analysis agents."""

    def __init__(self, name: str, role: str, description: str):
        self.name = name
        self.role = role
        self.description = description
        self.messages: List[AgentMessage] = []

    def log(self, msg: str):
        logger.info(f"[{self.name}] {msg}")

    def send_message(self, content: Dict[str, Any], msg_type: str = "analysis") -> AgentMessage:
        message = AgentMessage(
            sender=self.name,
            content=content,
            message_type=msg_type,
        )
        self.messages.append(message)
        return message

    @abstractmethod
    def analyze(self, company: str, **kwargs) -> AgentReport:
        """Run this agent's analysis on a company."""
        pass

    def receive_message(self, message: AgentMessage):
        """Receive a message from another agent."""
        self.messages.append(message)
        self.log(f"Received {message.message_type} from {message.sender}")
