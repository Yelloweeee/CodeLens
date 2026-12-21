import React, { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import dagre from "dagre";
import ReactFlow, {
  Background,
  Controls,
  MarkerType,
  PanOnScrollMode,
} from "reactflow";
import {
  AlertCircle,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  FolderGit2,
  GitBranch,
  Loader2,
  Network,
  Pencil,
  Plus,
  Search,
  Send,
  Settings,
  Trash2,
  X,
} from "lucide-react";
import { apiRequest } from "./services/api.js";

const SUGGESTIONS = [
  "How is the repository structured?",
  "What is the main entry point?",
  "Explain the core components.",
  "How do the main functions interact?",
];

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const DEFAULT_ANSWER_DEPTH = 2;
const MAX_ANSWER_DEPTH = 5;
const GRAPH_NODE_WIDTH = 220;
const GRAPH_SCROLL_PADDING = 32;

function normalizeAnswerDepth(value) {
  const depth = Number(value || DEFAULT_ANSWER_DEPTH);
  return Math.min(MAX_ANSWER_DEPTH, Math.max(1, Math.trunc(depth)));
}

function layoutGraph(nodes, edges) {
  const graph = new dagre.graphlib.Graph();
  graph.setDefaultEdgeLabel(() => ({}));
  graph.setGraph({ rankdir: "TB", nodesep: 60, ranksep: 90 });
  nodes.forEach((node) => graph.setNode(node.id, { width: GRAPH_NODE_WIDTH, height: 58 }));
  edges.forEach((edge) => graph.setEdge(edge.source, edge.target));
  dagre.layout(graph);
  return nodes.map((node) => {
    const position = graph.node(node.id);
    return {
      ...node,
      position: { x: position.x - GRAPH_NODE_WIDTH / 2, y: position.y - 29 },
      targetPosition: "top",
      sourcePosition: "bottom",
    };
  });
}

function MarkdownCode({ children, className, ...props }) {
  const [copied, setCopied] = useState(false);
  if (!className) {
    return <code className="inline-code" {...props}>{children}</code>;
  }
  async function copy() {
    await navigator.clipboard.writeText(String(children).replace(/\n$/, ""));
    setCopied(true);
    setTimeout(() => setCopied(false), 1200);
  }
  return (
    <div className="code-block">
      <button type="button" onClick={copy}><Copy size={14} />{copied ? "Copied" : "Copy"}</button>
      <pre><code className={className} {...props}>{children}</code></pre>
    </div>
  );
}

function MarkdownTable({ node, ...props }) {
  return <div className="markdown-table"><table {...props} /></div>;
}

export default function App() {
  const [repositories, setRepositories] = useState([]);
  const [repositoryId, setRepositoryId] = useState("");
  const [repositoryName, setRepositoryName] = useState("");
  const [conversations, setConversations] = useState([]);
  const [conversationId, setConversationId] = useState("");
  const [chatByKey, setChatByKey] = useState({});
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState("");
  const [activeView, setActiveView] = useState("chat");
  const [showRepository, setShowRepository] = useState(false);
  const [repositoryUrl, setRepositoryUrl] = useState("");
  const [indexing, setIndexing] = useState(false);
  const [indexStatus, setIndexStatus] = useState("");
  const [showSettings, setShowSettings] = useState(false);
  const [mode, setMode] = useState("graph");
  const [topK, setTopK] = useState(5);
  const [answerDepth, setAnswerDepth] = useState(String(DEFAULT_ANSWER_DEPTH));
  const [symbolQuery, setSymbolQuery] = useState("");
  const [symbols, setSymbols] = useState([]);
  const [symbolLoading, setSymbolLoading] = useState(false);
  const [showGraph, setShowGraph] = useState(false);
  const [graphSymbol, setGraphSymbol] = useState("");
  const [nodes, setNodes] = useState([]);
  const [edges, setEdges] = useState([]);
  const [graphLoading, setGraphLoading] = useState(false);
  const [graphNotice, setGraphNotice] = useState("");
  const [expandedSources, setExpandedSources] = useState({});
  const endRef = useRef(null);
  const pollActive = useRef(true);
  const repositoryIdRef = useRef("");
  const conversationIdRef = useRef("");
  const graphRequest = useRef(null);

  const chatKey = `${repositoryId}:${conversationId || "standalone"}`;
  const messages = chatByKey[chatKey] || [];
  const graphScrollExtent = useMemo(() => {
    if (!nodes.length) return undefined;

    let left = Infinity;
    let right = -Infinity;
    for (const { position } of nodes) {
      left = Math.min(left, position.x);
      right = Math.max(right, position.x + GRAPH_NODE_WIDTH);
    }
    return [[left - GRAPH_SCROLL_PADDING, -Infinity], [right + GRAPH_SCROLL_PADDING, Infinity]];
  }, [nodes]);

  useEffect(() => {
    repositoryIdRef.current = repositoryId;
  }, [repositoryId]);

  useEffect(() => {
    conversationIdRef.current = conversationId;
  }, [conversationId]);

  async function loadConversationMessages(repoId, convId) {
    if (!repoId || !convId) return;
    try {
      const data = await apiRequest(
        `/repositories/${encodeURIComponent(repoId)}/conversations/${encodeURIComponent(convId)}`
      );
      const conversation = data.conversation;
      const restored = (conversation.messages || []).map((message) => ({
        role: message.role,
        content: message.content,
        references: message.sources || [],
      }));
      setChatByKey((previous) => ({
        ...previous,
        [`${repoId}:${convId}`]: restored,
      }));
    } catch (err) {
      setError(err.message);
    }
  }

  async function loadConversations(repoId) {
    if (!repoId) {
      setConversations([]);
      setConversationId("");
      return;
    }
    const data = await apiRequest(
      `/repositories/${encodeURIComponent(repoId)}/conversations`
    );
    const items = data.conversations || [];
    setConversations(items);
    const selectedId =
      items.some((item) => item.conversation_id === conversationIdRef.current)
        ? conversationIdRef.current
        : items[0]?.conversation_id || "";
    setConversationId(selectedId);
    conversationIdRef.current = selectedId;
    if (selectedId) {
      await loadConversationMessages(repoId, selectedId);
    }
  }

  async function loadRepositories(preferredId) {
    const data = await apiRequest("/repositories");
    const items = data.repositories || [];
    setRepositories(items);
    const selectedId = preferredId || repositoryIdRef.current;
    const selected = items.find((item) => item.repository_id === selectedId) || items[0];
    if ((selected?.repository_id || "") !== repositoryIdRef.current) {
      await selectRepository(selected || { repository_id: "", name: "" });
    }
  }

  function openRepositoryPicker() {
    setShowRepository(true);
    loadRepositories().catch((err) => setError(err.message));
  }

  useEffect(() => {
    loadRepositories().catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, asking]);

  useEffect(() => () => {
    pollActive.current = false;
  }, []);

  async function selectRepository(item) {
    setRepositoryId(item.repository_id);
    repositoryIdRef.current = item.repository_id;
    setRepositoryName(item.name);
    setConversationId("");
    conversationIdRef.current = "";
    setActiveView("chat");
    setError("");
    setSymbols([]);
    setExpandedSources({});
    await loadConversations(item.repository_id);
  }

  async function createConversation() {
    if (!repositoryId) return;
    try {
      const data = await apiRequest(
        `/repositories/${encodeURIComponent(repositoryId)}/conversations`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: "New conversation" }),
        }
      );
      const conversation = data.conversation;
      setConversations((items) => [conversation, ...items]);
      setConversationId(conversation.conversation_id);
      conversationIdRef.current = conversation.conversation_id;
      setChatByKey((previous) => ({
        ...previous,
        [`${repositoryId}:${conversation.conversation_id}`]: [],
      }));
      setActiveView("chat");
    } catch (err) {
      setError(err.message);
    }
  }

  async function renameConversation(item) {
    const title = window.prompt("Rename conversation", item.title);
    if (!title?.trim()) return;
    try {
      const data = await apiRequest(
        `/repositories/${encodeURIComponent(repositoryId)}/conversations/${item.conversation_id}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: title.trim() }),
        }
      );
      setConversations((items) => items.map((entry) =>
        entry.conversation_id === item.conversation_id ? data.conversation : entry
      ));
    } catch (err) {
      setError(err.message);
    }
  }

  async function deleteConversation(item) {
    if (!window.confirm("Delete this conversation?")) return;
    try {
      await apiRequest(
        `/repositories/${encodeURIComponent(repositoryId)}/conversations/${item.conversation_id}`,
        { method: "DELETE" }
      );
      const remaining = conversations.filter(
        (entry) => entry.conversation_id !== item.conversation_id
      );
      setConversations(remaining);
      if (conversationId === item.conversation_id) {
        const selectedId = remaining[0]?.conversation_id || "";
        setConversationId(selectedId);
        conversationIdRef.current = selectedId;
        if (selectedId) {
          loadConversationMessages(repositoryId, selectedId);
        } else {
          setChatByKey((previous) => ({
            ...previous,
            [`${repositoryId}:standalone`]: [],
          }));
        }
      }
    } catch (err) {
      setError(err.message);
    }
  }

  async function addRepository() {
    if (!repositoryUrl.trim() || indexing) return;
    setIndexing(true);
    setIndexStatus("Submitting...");
    setError("");
    pollActive.current = true;
    try {
      const submitted = await apiRequest("/repositories/index", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repository_url: repositoryUrl.trim() }),
      });
      const started = Date.now();
      let status;
      while (pollActive.current && Date.now() - started < 20 * 60 * 1000) {
        status = await apiRequest(
          `/repositories/${encodeURIComponent(submitted.repository_id)}/status`
        );
        setIndexStatus(status.status || "Processing...");
        if (["completed", "ready", "indexed"].includes(status.status)) break;
        if (["failed", "error"].includes(status.status)) {
          throw new Error(status.error || "Repository indexing failed.");
        }
        await sleep(2000);
      }
      if (!status || !["completed", "ready", "indexed"].includes(status.status)) {
        throw new Error("Repository indexing did not complete.");
      }
      await loadRepositories(submitted.repository_id);
      setRepositoryUrl("");
      setShowRepository(false);
      if (status.result?.structural_complete === false) {
        setError(status.result.structural_error || "Structural analysis did not complete.");
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setIndexing(false);
      setIndexStatus("");
    }
  }

  async function ask(customQuestion) {
    const text = typeof customQuestion === "string" ? customQuestion.trim() : question.trim();
    if (!text || !repositoryId || asking) return;

    let convId = conversationId;
    if (!convId) {
      const data = await apiRequest(
        `/repositories/${encodeURIComponent(repositoryId)}/conversations`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: "New conversation" }),
        }
      );
      convId = data.conversation.conversation_id;
      setConversationId(convId);
      conversationIdRef.current = convId;
      setConversations((items) => [data.conversation, ...items]);
    }

    const originalRepo = repositoryId;
    const originalConv = convId;
    const key = `${originalRepo}:${originalConv}`;
    setQuestion("");
    setError("");
    setAsking(true);
    setChatByKey((previous) => ({
      ...previous,
      [key]: [...(previous[key] || []), { role: "user", content: text }],
    }));

    try {
      const data = await apiRequest(
        `/repositories/${encodeURIComponent(originalRepo)}/ask`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: text,
            mode,
            top_k: Number(topK),
            depth: mode === "graph" ? normalizeAnswerDepth(answerDepth) : undefined,
            conversation_id: originalConv,
          }),
        }
      );
      setChatByKey((previous) => ({
        ...previous,
        [key]: [
          ...(previous[key] || []),
          {
            role: "assistant",
            content: data.answer,
            references: data.retrieved_chunks || [],
            mode,
          },
        ],
      }));
      const refreshed = await apiRequest(
        `/repositories/${encodeURIComponent(originalRepo)}/conversations`
      );
      if (repositoryIdRef.current === originalRepo) {
        setConversations(refreshed.conversations || []);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setAsking(false);
    }
  }

  async function searchSymbols() {
    if (!repositoryId) return;
    setSymbolLoading(true);
    setError("");
    try {
      const suffix = symbolQuery.trim()
        ? `?query=${encodeURIComponent(symbolQuery.trim())}`
        : "";
      const data = await apiRequest(
        `/repositories/${encodeURIComponent(repositoryId)}/symbols${suffix}`
      );
      setSymbols(data.symbols || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setSymbolLoading(false);
    }
  }

  async function loadGraph(symbol) {
    if (!repositoryId) return;
    graphRequest.current?.abort();
    const request = new AbortController();
    graphRequest.current = request;
    setShowGraph(true);
    setGraphSymbol(symbol || "");
    setGraphLoading(true);
    setGraphNotice("");
    setNodes([]);
    setEdges([]);
    try {
      const suffix = symbol ? `?symbol=${encodeURIComponent(symbol)}` : "";
      const data = await apiRequest(
        `/repositories/${encodeURIComponent(repositoryId)}/graph${suffix}`,
        { signal: request.signal }
      );
      if (request.signal.aborted) return;
      const nodeIds = new Set(data.nodes.map((node) => node.symbol_id));
      const flowNodes = data.nodes.map((node) => ({
        id: node.symbol_id,
        position: { x: 0, y: 0 },
        data: {
          label: (
            <div className="graph-node-label">
              <Code2 size={14} />
              <span>{node.symbol_name || node.qualified_name}</span>
            </div>
          ),
        },
        style: {
          width: GRAPH_NODE_WIDTH,
          minHeight: 58,
          background: node.symbol_id === data.selected_symbol_id ? "#1f2937" : "#111827",
          color: "#e5e7eb",
          border: node.symbol_id === data.selected_symbol_id
            ? "1px solid #60a5fa"
            : "1px solid #374151",
          borderRadius: 6,
          fontSize: 12,
        },
      }));
      const flowEdges = data.edges
        .filter((edge) => nodeIds.has(edge.source) && nodeIds.has(edge.target))
        .map((edge, index) => ({
          id: `edge-${index}`,
          source: edge.source,
          target: edge.target,
          label: edge.call_text || "",
          type: "smoothstep",
          markerEnd: { type: MarkerType.ArrowClosed, color: "#64748b" },
          style: { stroke: "#64748b", strokeWidth: 1.5 },
          labelStyle: { fill: "#cbd5e1", fontSize: 10 },
          labelBgStyle: { fill: "#111827" },
        }));
      setNodes(layoutGraph(flowNodes, flowEdges));
      setEdges(flowEdges);
      if (!flowNodes.length) setGraphNotice("No symbols matched this graph view.");
      else if (!flowEdges.length) setGraphNotice("No resolved call relationships were found.");
    } catch (err) {
      if (!request.signal.aborted) setGraphNotice(err.message);
    } finally {
      if (graphRequest.current === request) {
        graphRequest.current = null;
        setGraphLoading(false);
      }
    }
  }

  function closeGraph() {
    graphRequest.current?.abort();
    setShowGraph(false);
  }

  if (showGraph) {
    return (
      <main className="graph-view" aria-labelledby="call-graph-title">
        <header className="graph-header">
          <div className="graph-heading">
            <h1 id="call-graph-title">Call graph</h1>
            {graphSymbol ? <code>{graphSymbol}</code> : <span>{repositoryName}</span>}
          </div>
          <button type="button" className="icon-button graph-close" aria-label="Close call graph" onClick={closeGraph}>
            <X size={18} />
          </button>
        </header>
        {nodes.length > 0 && (
          <ReactFlow
            className="graph-canvas"
            nodes={nodes}
            edges={edges}
            fitView
            fitViewOptions={{ padding: 0.2 }}
            minZoom={0.01}
            maxZoom={2}
            proOptions={{ hideAttribution: true }}
            nodesDraggable={false}
            nodesConnectable={false}
            nodesFocusable={false}
            edgesFocusable={false}
            elementsSelectable={false}
            panOnDrag={false}
            panOnScroll
            panOnScrollMode={PanOnScrollMode.Horizontal}
            translateExtent={graphScrollExtent}
            panActivationKeyCode={null}
            zoomOnScroll={false}
            zoomOnPinch={false}
            zoomOnDoubleClick={false}
            zoomActivationKeyCode={null}
            disableKeyboardA11y
          >
            <Background color="#334155" gap={24} size={1} />
            <Controls showFitView={false} showInteractive={false} />
          </ReactFlow>
        )}
        {(graphLoading || graphNotice) && (
          <p className="graph-notice" role="status">{graphLoading ? "Constructing call graph…" : graphNotice}</p>
        )}
      </main>
    );
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><Code2 size={19} /><strong>CodeLens</strong></div>
        <button className="new-chat" onClick={createConversation} disabled={!repositoryId}><Plus size={16} />New chat</button>
        <div className="sidebar-section">
          <div className="section-label">Repository</div>
          <button className="repository-select" onClick={openRepositoryPicker}>
            <FolderGit2 size={16} /><span>{repositoryName || "Select repository"}</span><ChevronDown size={14} />
          </button>
          <button className="text-button" onClick={openRepositoryPicker}><Plus size={14} />Add repository</button>
        </div>
        <div className="sidebar-section conversations">
          <div className="section-label">Chats</div>
          {conversations.map((item) => (
            <div className={`conversation-row ${item.conversation_id === conversationId ? "active" : ""}`} key={item.conversation_id}>
              <button
                className="conversation-name"
                onClick={() => {
                  setConversationId(item.conversation_id);
                  conversationIdRef.current = item.conversation_id;
                  setActiveView("chat");
                  loadConversationMessages(repositoryId, item.conversation_id);
                }}
              >
                {item.title || "New conversation"}
              </button>
              <button className="row-action" onClick={() => renameConversation(item)} aria-label="Rename"><Pencil size={13} /></button>
              <button className="row-action" onClick={() => deleteConversation(item)} aria-label="Delete"><Trash2 size={13} /></button>
            </div>
          ))}
          {repositoryId && conversations.length === 0 && <p className="empty-sidebar">No chats yet</p>}
        </div>
        <div className="sidebar-section explore">
          <div className="section-label">Explore</div>
          <button className={activeView === "symbols" ? "nav-item active" : "nav-item"} onClick={() => setActiveView("symbols")}><Search size={15} />Symbol explorer</button>
          <button className="nav-item" onClick={() => loadGraph()} disabled={!repositoryId}><Network size={15} />Call graph</button>
        </div>
        <button className="settings-button" onClick={() => setShowSettings(true)}><Settings size={16} />Settings</button>
      </aside>

      <main className="main-area">
        <header className="main-header">
          <div><strong>{repositoryName || "CodeLens"}</strong>{activeView === "symbols" && <span> / Symbol explorer</span>}</div>
          <button className="icon-button" onClick={() => setShowSettings(true)} aria-label="Settings"><Settings size={17} /></button>
        </header>
        {error && <div className="error-banner"><AlertCircle size={15} /><span>{error}</span><button onClick={() => setError("")}>Dismiss</button></div>}

        {activeView === "chat" && (
          <div className="chat-layout">
            <div className="chat-scroll">
              <div className="chat-content">
                {messages.length === 0 ? (
                  <div className="empty-chat">
                    <h1>Ask about your codebase</h1>
                    {repositoryId ? (
                      <div className="suggestions">
                        {SUGGESTIONS.map((suggestion) => (
                          <button key={suggestion} onClick={() => ask(suggestion)}>{suggestion}</button>
                        ))}
                      </div>
                    ) : <p>Add a repository to begin.</p>}
                  </div>
                ) : messages.map((message, index) => (
                  <div className={`message ${message.role}`} key={`${index}-${message.role}`}>
                    {message.role === "assistant" && <div className="assistant-label"><Code2 size={15} /><span>CodeLens</span><small>{message.mode}</small></div>}
                    {message.role === "user" ? (
                      <div className="user-message">{message.content}</div>
                    ) : (
                      <div className="assistant-message">
                        <ReactMarkdown remarkPlugins={[remarkGfm]} components={{ code: MarkdownCode, table: MarkdownTable }}>
                          {message.content}
                        </ReactMarkdown>
                        {message.references?.length > 0 && (
                          <div className="sources">
                            <button onClick={() => setExpandedSources((previous) => ({ ...previous, [index]: !previous[index] }))}>
                              Sources · {message.references.length}
                              {expandedSources[index] ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                            </button>
                            {expandedSources[index] && (
                              <div className="source-list">
                                {message.references.map((source, sourceIndex) => {
                                  const metadata = source.metadata || source;
                                  const name = metadata.qualified_name || metadata.name || "Code reference";
                                  return (
                                    <div className="source-item" key={sourceIndex}>
                                      <div><strong>{name}</strong><code>{metadata.file_path}:{metadata.start_line}-{metadata.end_line}</code></div>
                                      {name && !name.startsWith("<") && <button onClick={() => loadGraph(name)}>Graph</button>}
                                    </div>
                                  );
                                })}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                ))}
                {asking && <div className="thinking"><Loader2 size={15} className="spinner" />Retrieving code and generating an answer...</div>}
                <div ref={endRef} />
              </div>
            </div>
            <div className="composer-wrap">
              <div className="composer">
                <textarea
                  value={question}
                  placeholder={repositoryId ? "Ask about your codebase…" : "Select a repository first"}
                  disabled={!repositoryId || asking}
                  onChange={(event) => setQuestion(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" && !event.shiftKey) {
                      event.preventDefault();
                      ask();
                    }
                  }}
                />
                <button onClick={() => ask()} disabled={!repositoryId || asking || !question.trim()} aria-label="Send">
                  {asking ? <Loader2 size={17} className="spinner" /> : <Send size={17} />}
                </button>
              </div>
            </div>
          </div>
        )}

        {activeView === "symbols" && (
          <div className="view-page">
            <h1>Symbol explorer</h1>
            <div className="search-row">
              <Search size={16} />
              <input value={symbolQuery} placeholder="Search functions or classes" onChange={(event) => setSymbolQuery(event.target.value)} onKeyDown={(event) => event.key === "Enter" && searchSymbols()} />
              <button onClick={searchSymbols} disabled={symbolLoading}>{symbolLoading ? <Loader2 size={15} className="spinner" /> : "Search"}</button>
            </div>
            <div className="symbol-list">
              {symbols.map((symbol) => (
                <div className="symbol-row" key={symbol.symbol_id}>
                  <Code2 size={16} />
                  <div><strong>{symbol.qualified_name}</strong><code>{symbol.file_path}:{symbol.start_line}-{symbol.end_line}</code>{symbol.signature && <code>{symbol.signature}</code>}</div>
                  <button onClick={() => loadGraph(symbol.qualified_name)}><Network size={14} />Graph</button>
                </div>
              ))}
              {!symbolLoading && symbols.length === 0 && <p className="empty-view">Search for a function or class, or leave the field empty to list symbols.</p>}
            </div>
          </div>
        )}

      </main>

      {showRepository && (
        <div className="modal-backdrop" onMouseDown={() => !indexing && setShowRepository(false)}>
          <div className="modal" onMouseDown={(event) => event.stopPropagation()}>
            <div className="modal-header"><h2>Repositories</h2><button onClick={() => setShowRepository(false)} disabled={indexing}><X size={17} /></button></div>
            {repositories.map((item) => (
              <button className={`modal-repository ${item.repository_id === repositoryId ? "active" : ""}`} key={item.repository_id} onClick={() => { selectRepository(item); setShowRepository(false); }}>
                <GitBranch size={15} /><span>{item.name}</span>
              </button>
            ))}
            <div className="add-repository">
              <label>Repository URL</label>
              <input value={repositoryUrl} placeholder="https://github.com/org/repository" onChange={(event) => setRepositoryUrl(event.target.value)} disabled={indexing} />
              <button onClick={addRepository} disabled={indexing || !repositoryUrl.trim()}>
                {indexing ? <Loader2 size={15} className="spinner" /> : <Plus size={15} />}
                {indexing ? (indexStatus || "Indexing") : "Index repository"}
              </button>
            </div>
          </div>
        </div>
      )}

      {showSettings && (
        <div className="modal-backdrop" onMouseDown={() => setShowSettings(false)}>
          <div className="modal settings-modal" onMouseDown={(event) => event.stopPropagation()}>
            <div className="modal-header"><h2>Retrieval settings</h2><button onClick={() => setShowSettings(false)}><X size={17} /></button></div>
            <label>Mode</label>
            <div className="mode-list">
              {["vector", "hybrid", "graph"].map((item) => (
                <button key={item} className={mode === item ? "active" : ""} onClick={() => setMode(item)}>{item[0].toUpperCase() + item.slice(1)}</button>
              ))}
            </div>
            <label htmlFor="top-k">Top-k</label>
            <input id="top-k" type="number" min={1} max={50} value={topK} onChange={(event) => setTopK(Math.min(50, Math.max(1, Number(event.target.value) || 1)))} />
            <label htmlFor="answer-depth">Answer retrieval depth</label>
            <input
              id="answer-depth"
              type="number"
              min={1}
              max={MAX_ANSWER_DEPTH}
              disabled={mode !== "graph"}
              value={answerDepth}
              onChange={(event) => setAnswerDepth(event.target.value)}
              onBlur={(event) => setAnswerDepth(String(normalizeAnswerDepth(event.target.value)))}
            />
            <button className="save-settings" onClick={() => setShowSettings(false)}>Done</button>
          </div>
        </div>
      )}
    </div>
  );
}
