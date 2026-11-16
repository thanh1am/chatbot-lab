import type { Technique } from "../types";

interface Props {
  groups: string[];
  techniques: Technique[];
  selected: string;
  disabled: boolean;
  onSelect: (id: string) => void;
  onEval: (technique?: string) => void;
}

export default function Sidebar({ groups, techniques, selected, disabled, onSelect, onEval }: Props) {
  return (
    <aside className="sidebar">
      <nav className="technique-list">
        {groups.map((group) => {
          const items = techniques.filter((technique) => technique.group === group);
          if (!items.length) return null;
          return (
            <section key={group} className="technique-group">
              <h2>{group}</h2>
              {items.map((technique) => (
                <button
                  key={technique.id}
                  className={`technique ${technique.id === selected ? "active" : ""}`}
                  onClick={() => onSelect(technique.id)}
                  disabled={disabled && technique.id !== selected}
                >
                  <span className="technique-title">{technique.title}</span>
                  <span className="technique-summary">{technique.summary}</span>
                  <span className="tags">
                    {technique.tags.map((tag) => (
                      <span key={tag} className="tag">
                        {tag}
                      </span>
                    ))}
                  </span>
                </button>
              ))}
            </section>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <button className="secondary" onClick={() => onEval(selected)}>
          Eval kỹ thuật này
        </button>
        <button className="secondary" onClick={() => onEval()}>
          Eval toàn bộ
        </button>
        <p className="hint">
          Golden set chạy trên model đang cấu hình, mỗi case kiểm tra một tính chất (không so khớp
          chuỗi cứng).
        </p>
      </div>
    </aside>
  );
}
