# 💡 Idea Proposal: AI-Powered Inventory Intelligence for Cement Warehouses

This document outlines the core problem statement, target environment, and the technical solution provided by the AI-powered video analytics system.

---

## 📌 Problem Statement

In traditional cement retail stores and warehouses, inventory management is highly manual, inefficient, and prone to discrepancy. The specific challenges include:

1. **Manual Tallying Errors**: Workers carry heavy cement bags into and out of storage in rapid succession. Manually counting these bags is exhausting, error-prone, and leads to incorrect daily stock records.
2. **Inventory Leakage & Theft**: Cement warehouses often suffer from undocumented stock movements (leakage) or direct theft, particularly during off-hours or busy periods.
3. **Orders Not Matching Loads**: A customer orders 10 bags, and nobody can confirm whether 10 or 15 were loaded.
4. **No Stock per Brand**: The owner does not know how many bags of each brand (UltraTech, Sagar, ...) are in the godown, especially when away.
5. **Lack of Auditable Timelines**: Store owners do not have a chronological, transparent ledger showing exactly when bags were loaded or unloaded, making it difficult to reconcile anomalies with specific employee shifts or delivery arrivals.
6. **Physical Occlusions & Fast Pace**: Workers walk close together, carrying bags stacked on their shoulders or backs. Standard camera solutions easily double-count, lose track, or fail to detect bags during these high-occlusion conditions.

---

## 🛠️ The Solution

This project implements an edge-computing AI system that serves as the single source of truth for inventory. By analyzing a single CCTV stream mounted at the storage room entrance, it automates stock tallying and alert logging.

### 1. Automated Counting & Tracking
* **Computer Vision Core**: The pipeline is designed for a custom-trained **YOLOv8** model that locates cement bags (not trained yet).
* **Temporal Association**: **ByteTrack** ensures that once a bag is detected, it is assigned a persistent tracking ID that follows it across frames, preventing multiple counts for a single bag.
* **Tripwire Logic**: A spatial line-crossing boundary checks the trajectory of tracking IDs to determine directionality:
  * **IN**: Increment the inventory ledger (workers bringing bags into storage).
  * **OUT**: Decrement the inventory ledger (workers carrying bags out to customers).

### Bills Against the Camera
* Each order or delivery is entered with its brands. The camera counts the bags that really move, and any difference is shown and alerted.
* Stock per brand comes from opening stock, deliveries and bills, and is checked by physical counts.

### 2. Real-Time Operations Monitoring
* **Streamlit Dashboard**: A dashboard designed for the owner's desktop in the office. It updates dynamically, presenting:
  * Current stock status.
  * Latest stock movements (IN/OUT log with ID references).
  * A chronological timeline of suspicious event logs.

### 3. Smart Threat Detection (Anomaly Alerts)
* **After-Hours Detection**: Outside business hours, a person on camera or any stock movement raises an alert.
* **Vanishing Object Detection (optional, off by default)**: Flags a bag that disappears from storage *without* crossing the exit tripwire. Only suitable for a camera that can always see every stored bag.
* **SMTP Notification**: The anomaly engine records the event in the local SQLite database and dispatches email alerts to the owner.

### 4. Edge-Grade Resilience (Phase 1 Target)
* **Transactional Ledger**: Each movement is written immediately in one SQLite transaction (about a millisecond), so none are lost on shutdown.
* **Write-Ahead Logging (WAL)**: Ensures the database is crash-resilient and never locks or corrupts during sudden power outages or concurrent Streamlit dashboard refreshes.
* **Auto-Reconnect**: Survives network, CCTV and power drops by retrying until the camera returns.
