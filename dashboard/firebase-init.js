import { initializeApp } from "https://www.gstatic.com/firebasejs/13.5.1/firebase-app.js";
import { getAnalytics } from "https://www.gstatic.com/firebasejs/13.5.1/firebase-analytics.js";
import { getDatabase, ref, set, push } from "https://www.gstatic.com/firebasejs/13.5.1/firebase-database.js";

const firebaseConfig = {
  apiKey: "AIzaSyA65WW6STsKZc_QS-fW6DJ231Io8P_112o",
  authDomain: "python-project-406a2.firebaseapp.com",
  databaseURL: "https://python-project-406a2-default-rtdb.asia-southeast1.firebasedatabase.app",
  projectId: "python-project-406a2",
  storageBucket: "python-project-406a2.firebasestorage.app",
  messagingSenderId: "131240062099",
  appId: "1:131240062099:web:109a0f4c66f39dbac2b166",
  measurementId: "G-V2743DBB50"
};

const app = initializeApp(firebaseConfig);
const analytics = getAnalytics(app);
const db = getDatabase(app);

window.firebaseClient = {
  app,
  analytics,
  db,
  async syncSnapshot(snapshot) {
    try {
      await set(ref(db, "delivery_analytics/latest_snapshot"), {
        ...snapshot,
        synced_from: "web_dashboard",
        updated_at: new Date().toISOString(),
      });
      return { ok: true };
    } catch (err) {
      return { ok: false, error: err?.message || String(err) };
    }
  },
  async logPrediction(input, result) {
    try {
      await push(ref(db, "delivery_analytics/predictions"), {
        timestamp: new Date().toISOString(),
        input,
        result,
      });
      return { ok: true };
    } catch (err) {
      return { ok: false, error: err?.message || String(err) };
    }
  },
};
