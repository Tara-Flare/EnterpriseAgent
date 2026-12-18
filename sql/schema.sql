CREATE TABLE IF NOT EXISTS employees (
    employee_id VARCHAR(8) NOT NULL,
    full_name VARCHAR(64) NOT NULL,
    email VARCHAR(128) NOT NULL,
    department ENUM('hr', 'finance', 'admin', 'it', 'product') NOT NULL,
    job_level CHAR(2) NOT NULL,
    role ENUM('employee', 'manager', 'admin') NOT NULL,
    manager_id VARCHAR(8) NULL,
    hire_date DATE NOT NULL,
    status ENUM('active', 'terminated') NOT NULL DEFAULT 'active',
    PRIMARY KEY (employee_id),
    UNIQUE KEY uk_employees_email (email),
    KEY idx_employees_department (department),
    KEY idx_employees_role (role),
    KEY idx_employees_manager (manager_id),
    CONSTRAINT fk_employees_manager FOREIGN KEY (manager_id)
        REFERENCES employees (employee_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS leave_balances (
    employee_id VARCHAR(8) NOT NULL,
    year SMALLINT NOT NULL,
    total_days INT NOT NULL,
    used_days INT NOT NULL,
    remaining_days INT NOT NULL,
    PRIMARY KEY (employee_id, year),
    CONSTRAINT fk_leave_balances_employee FOREIGN KEY (employee_id)
        REFERENCES employees (employee_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS leave_records (
    leave_id VARCHAR(8) NOT NULL,
    employee_id VARCHAR(8) NOT NULL,
    leave_type ENUM('annual', 'sick', 'personal') NOT NULL,
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    days INT NOT NULL,
    status ENUM('approved', 'pending', 'rejected') NOT NULL,
    submitted_date DATE NOT NULL,
    reason VARCHAR(255) NOT NULL,
    PRIMARY KEY (leave_id),
    KEY idx_leave_records_employee (employee_id),
    KEY idx_leave_records_status (status),
    KEY idx_leave_records_start (start_date),
    CONSTRAINT fk_leave_records_employee FOREIGN KEY (employee_id)
        REFERENCES employees (employee_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS expense_claims (
    expense_id VARCHAR(12) NOT NULL,
    employee_id VARCHAR(8) NOT NULL,
    department ENUM('hr', 'finance', 'admin', 'it', 'product') NOT NULL,
    category ENUM('travel', 'office', 'meals', 'training', 'other') NOT NULL,
    amount_cny DECIMAL(12, 2) NOT NULL,
    expense_date DATE NOT NULL,
    submit_date DATE NOT NULL,
    status ENUM('approved', 'pending', 'rejected') NOT NULL,
    description VARCHAR(255) NOT NULL,
    trip_city VARCHAR(32) NULL,
    trip_nights INT NULL,
    accommodation_cap_cny DECIMAL(12, 2) NULL,
    approved_amount_cny DECIMAL(12, 2) NOT NULL DEFAULT 0.00,
    PRIMARY KEY (expense_id),
    KEY idx_expense_claims_employee (employee_id),
    KEY idx_expense_claims_department (department),
    KEY idx_expense_claims_status (status),
    KEY idx_expense_claims_date (expense_date),
    KEY idx_expense_claims_category (category),
    CONSTRAINT fk_expense_claims_employee FOREIGN KEY (employee_id)
        REFERENCES employees (employee_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS approval_records (
    approval_id VARCHAR(12) NOT NULL,
    expense_id VARCHAR(12) NOT NULL,
    approver_id VARCHAR(8) NOT NULL,
    approver_role ENUM('employee', 'manager', 'admin') NOT NULL,
    status ENUM('approved', 'pending', 'rejected') NOT NULL,
    decision_date DATE NULL,
    comment VARCHAR(255) NOT NULL,
    PRIMARY KEY (approval_id),
    UNIQUE KEY uk_approval_records_expense (expense_id),
    KEY idx_approval_records_approver (approver_id),
    KEY idx_approval_records_status (status),
    CONSTRAINT fk_approval_records_expense FOREIGN KEY (expense_id)
        REFERENCES expense_claims (expense_id),
    CONSTRAINT fk_approval_records_approver FOREIGN KEY (approver_id)
        REFERENCES employees (employee_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
